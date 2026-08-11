#include <omp.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "common.h"

namespace traffic_prng {
extern PRNG* engine;
}

namespace {

// Allocated once at this size so the tuner can switch bucket counts mid-run
// without reallocating. Keep >= max(BUCKET_CANDIDATES).
constexpr int MAX_BUCKETS = 1024;

const std::vector<int> BUCKET_CANDIDATES = {64, 128, 256, 512, 1024};

using Bucket = std::vector<int>;                       // car ids in one bucket
using LaneBuckets = std::vector<std::vector<Bucket>>;  // [lane][bucket]

LaneBuckets makeLaneBuckets() {
    return LaneBuckets(2, std::vector<Bucket>(MAX_BUCKETS));
}

// Two-lane Nagel-Schreckenberg traffic simulation on a circular road.
//
// Car state lives in structure-of-arrays form (pos_/vel_/ln_) indexed by car
// id, so the hot loops walk one field at a time.

class TrafficSim {
 public:
    TrafficSim(const Params& params, std::vector<Car> cars)
        : n_(params.n), L_(params.L), vmax_(params.vmax), p_dec_(params.p_dec),
          p_start_(params.p_start), steps_(params.steps),
          num_threads_(omp_get_max_threads()),
          buckets_(makeLaneBuckets()),
          local_buckets_(num_threads_, makeLaneBuckets()),
          tuning_steps_(std::min<int>(BUCKET_CANDIDATES.size(), params.steps)),
          candidate_times_(BUCKET_CANDIDATES.size(), 0.0),
          cars_(std::move(cars)) {

        allocateCarArrays();
        loadInitialState();
        reserveBuckets();
    }

    void run() {
        #pragma omp parallel
        rebuildIndex();

        for (int timestep = 0; timestep < steps_; ++timestep) {
            selectBucketCount(timestep);
            const double step_start = omp_get_wtime();

            drawCoins();

            // One parallel region for the whole timestep. The implicit
            // barriers at the end of each `omp for` separate the phases, so
            // threads fork once per step instead of once per phase.
            #pragma omp parallel
            {
                decideLaneChanges();
                applyLaneChanges();
                rebuildIndex();  // lanes moved, so the index is stale

                computeVelocities();
                applyVelocitiesAndMove();
                rebuildIndex();  // positions moved, so it's stale again
            }

            if (timestep < tuning_steps_) {
                candidate_times_[tuning_idx_] += omp_get_wtime() - step_start;
            }

            for (int i = 0; i < n_; ++i) {
                cars_[i].position = pos_[i];
                cars_[i].v = vel_[i];
                cars_[i].lane = ln_[i];
            }
            reportResult(cars_, timestep);
        }

        reportFinalResult(cars_);
    }

 private:
    // Every per-car array is size n; the flags start cleared.
    void allocateCarArrays() {
        pos_.resize(n_);
        vel_.resize(n_);
        ln_.resize(n_);
        new_v_.resize(n_);
        lane0_idx_.resize(n_);
        lane1_idx_.resize(n_);
        next_in_lane_.resize(n_);

        deferred_start_.assign(n_, 0);
        should_change_lane_.assign(n_, 0);
        new_deferred_.assign(n_, 0);
        ss_coin_.assign(n_, 0);
        dec_coin_.assign(n_, 0);
    }

    // Unpack the input cars into the structure-of-arrays (SOA) layout.
    void loadInitialState() {
        for (int i = 0; i < n_; ++i) {
            pos_[i] = cars_[i].position;
            vel_[i] = cars_[i].v;
            ln_[i] = cars_[i].lane;
        }
    }

    // Reserve once so the per-timestep clear()/push_back() cycle never grows a
    // vector. Sized for the smallest bucket count, so larger counts
    // over-reserve. The +100 and +10 are slop for small n and uneven occupancy.
    void reserveBuckets() {
        const int per_bucket = (n_ / BUCKET_CANDIDATES.front()) + 100;
        const int per_thread = per_bucket / num_threads_ + 10;
        for (int lane = 0; lane < 2; ++lane) {
            for (int b = 0; b < MAX_BUCKETS; ++b) {
                buckets_[lane][b].reserve(per_bucket);
                for (int t = 0; t < num_threads_; ++t) {
                    local_buckets_[t][lane][b].reserve(per_thread);
                }
            }
        }
    }

    // Forward distance from `from` to `to` around the ring. Always positive: a
    // car at the same position counts as a full lap ahead.
    int dist(int from, int to) const {
        int d = to - from;
        if (d <= 0) d += L_;
        return d;
    }

    // Index of the first car in the lane at or past my_pos, or past it only if
    // skip_equal. The lane index is kept sorted by rebuildIndex(), so this is
    // O(log n) rather than a scan, and it is what the three queries below are
    // built from.
    int lowerBound(const int* lane_idx, int lane_size, int my_pos,
                   bool skip_equal) const {
        int lo = 0, hi = lane_size;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            const int p = pos_[lane_idx[mid]];
            if (skip_equal ? p <= my_pos : p < my_pos)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    // Nearest car strictly ahead. Returns {gap, car id}, or {L, -1} if empty.
    std::pair<int, int> findAheadInLane(const int* lane_idx, int lane_size,
                                        int my_pos) const {
        if (lane_size == 0) return {L_, -1};
        const int lo = lowerBound(lane_idx, lane_size, my_pos, true);
        const int ahead = lane_idx[lo % lane_size];  // wraps around the ring
        return {dist(my_pos, pos_[ahead]), ahead};
    }

    // Nearest car at or behind. Returns {gap, car id}, or {L, -1} if empty.
    std::pair<int, int> findBehindInLane(const int* lane_idx, int lane_size,
                                         int my_pos) const {
        if (lane_size == 0) return {L_, -1};
        const int lo = lowerBound(lane_idx, lane_size, my_pos, false);
        const int behind = lane_idx[(lo - 1 + lane_size) % lane_size];
        return {dist(pos_[behind], my_pos), behind};
    }

    bool posOccupiedInLane(const int* lane_idx, int lane_size,
                           int my_pos) const {
        if (lane_size == 0) return false;
        const int lo = lowerBound(lane_idx, lane_size, my_pos, false);
        return lo < lane_size && pos_[lane_idx[lo]] == my_pos;
    }

    // Parallel bucket sort: sorts cars by position within each lane and
    // rebuilds next_in_lane_.
    //
    // Positions are bounded integers, so a car's bucket is arithmetic rather
    // than a comparison. Threads scatter into private buckets, then the merge
    // switches to parallelising over buckets so each bucket has exactly one
    // writer. Neither phase needs a lock. Bucket index is monotonic in
    // position, so concatenating the buckets in order gives a sorted index.
    void rebuildIndex() {
        const int tid = omp_get_thread_num();
        
        // clear each thread's private buckets
        for (int lane = 0; lane < 2; ++lane) {
            for (int b = 0; b < num_buckets_; ++b) {
                local_buckets_[tid][lane][b].clear();  // keeps capacity
            }
        }
        #pragma omp barrier

        // Rebin cars from scratch, each thread writes into its private copy
        #pragma omp for schedule(static)
        for (int i = 0; i < n_; ++i) {
            // Multiply before dividing: L_ / num_buckets_ would truncate, and
            // the product can overflow 32 bits at large L.
            const int bucket_id = (long long)pos_[i] * num_buckets_ / L_;
            local_buckets_[tid][ln_[i]][bucket_id].push_back(i);
        }

        // Dynamic schedule because bucket occupancy is uneven under jamming.
        // idx assigned to exactly one thread, hence no race conditions
        #pragma omp for schedule(dynamic, 1)
        for (int idx = 0; idx < 2 * num_buckets_; ++idx) {
            const int lane = idx / num_buckets_;
            const int b = idx % num_buckets_;

            auto& merged = buckets_[lane][b];
            merged.clear();
            for (int t = 0; t < num_threads_; ++t) {
                for (int car : local_buckets_[t][lane][b]) merged.push_back(car);
            }

            // sort is only within the bucket, cache locality benefit
            std::sort(merged.begin(), merged.end(),
                      [this](int a, int c) { return pos_[a] < pos_[c]; });
        }

        // Flatten the buckets into one contiguous index per lane.
        #pragma omp single
        {
            lane0_size_ = 0;
            lane1_size_ = 0;
            for (int b = 0; b < num_buckets_; ++b) {
                for (int car : buckets_[0][b]) lane0_idx_[lane0_size_++] = car;
                for (int car : buckets_[1][b]) lane1_idx_[lane1_size_++] = car;
            }
        }

        #pragma omp for schedule(static)
        for (int j = 0; j < lane0_size_; ++j) {
            next_in_lane_[lane0_idx_[j]] = lane0_idx_[(j + 1) % lane0_size_];
        }
        #pragma omp for schedule(static)
        for (int j = 0; j < lane1_size_; ++j) {
            next_in_lane_[lane1_idx_[j]] = lane1_idx_[(j + 1) % lane1_size_];
        }
    }

    // Sequential on purpose. The reference PRNG is an LCG with global state,
    // so the draws have to happen in car-id order to reproduce its output
    // exactly. Pulling them into arrays up front is what lets everything
    // downstream run in parallel.
    void drawCoins() {
        for (int i = 0; i < n_; ++i) {
            ss_coin_[i] = flip_coin(p_start_, traffic_prng::engine);
            dec_coin_[i] = flip_coin(p_dec_, traffic_prng::engine);
        }
    }

    // A car moves over only if the target slot is free, it is actually being
    // held up where it is, the other lane gives it more room, and it wouldn't
    // cut off the car arriving behind it.
    bool wantsLaneChange(int i) const {
        const int my_lane = ln_[i], my_pos = pos_[i], my_v = vel_[i];
        const int* other = (my_lane == 0) ? lane1_idx_.data() : lane0_idx_.data();
        const int my_size = (my_lane == 0) ? lane0_size_ : lane1_size_;
        const int other_size = (my_lane == 0) ? lane1_size_ : lane0_size_;

        // Gap to the car ahead in my current lane.
        const int d2 =
            (my_size > 1) ? dist(my_pos, pos_[next_in_lane_[i]]) : L_;

        if (posOccupiedInLane(other, other_size, my_pos) || my_v < d2) {
            return false;
        }

        auto [d3, ahead_car] = findAheadInLane(other, other_size, my_pos);
        if (d2 >= d3) return false;

        auto [d0, behind_car] = findBehindInLane(other, other_size, my_pos);
        return d0 > ((behind_car >= 0) ? vel_[behind_car] : 0);
    }

    // Read-only over pos_/vel_/ln_. Decisions get recorded, not applied, so no
    // thread mutates state another thread is still reading.
    void decideLaneChanges() {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_; ++i) {
            should_change_lane_[i] = wantsLaneChange(i) ? 1 : 0;
        }
    }

    void applyLaneChanges() {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_; ++i) {
            if (should_change_lane_[i]) ln_[i] = 1 - ln_[i];
        }
    }

    // Nagel-Schreckenberg with slow start. Reads current state and writes into
    // the new_* buffers, so every car sees the same snapshot of its leader.
    void computeCarVelocity(int i) {
        int v = vel_[i];
        const int my_size = (ln_[i] == 0) ? lane0_size_ : lane1_size_;

        // Gap to, and speed of, the car ahead.
        int d = L_, v_next = 0;
        if (my_size > 1) {
            const int next_car = next_in_lane_[i];
            d = dist(pos_[i], pos_[next_car]);
            v_next = vel_[next_car];
        }

        bool braked = false, skip_to_step_4 = false, skip_rule_3 = false;
        bool def = false;

        // Rule 1, slow start: a stopped car with room either pulls away now or
        // defers, in which case it's committed to starting at v=1 next step.
        if (deferred_start_[i]) {
            v = 1;
            skip_rule_3 = true;
        } else if (v == 0 && d > 1 && !ss_coin_[i]) {
            v = 0;
            def = true;
            skip_to_step_4 = true;
        }

        if (!skip_to_step_4) {
            // Rule 2: brake, based on how the gap compares to the leader.
            if (d <= v && (v < v_next || v < 2)) {
                v = d - 1;
                braked = true;
            } else if (d <= v && v >= v_next && v >= 2) {
                v = std::min(d - 1, v - 2);
                braked = true;
            } else if (v < d && d <= 2 * v && v >= v_next) {
                v = v - (v - v_next) / 2;
                braked = true;
            }

            // Rule 3: accelerate, but only if rule 2 didn't already act.
            if (!braked && !skip_rule_3 && v < vmax_ && v + 1 < d) v = v + 1;

            // Rule 4: random deceleration.
            if (v > 0 && dec_coin_[i]) v = v - 1;
        }

        new_v_[i] = (v < 0) ? 0 : v;
        new_deferred_[i] = def;
    }

    void computeVelocities() {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_; ++i) computeCarVelocity(i);
    }

    void applyVelocitiesAndMove() {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_; ++i) {
            vel_[i] = new_v_[i];
            deferred_start_[i] = new_deferred_[i];
            int np = pos_[i] + vel_[i];
            if (np >= L_) np -= L_;
            pos_[i] = np;
        }
    }

    // Spend the first few timesteps trying each candidate bucket count, then
    // keep the fastest for the rest of the run. Coarse: one sample each, and
    // the sample covers the whole timestep rather than just the sort.
    void selectBucketCount(int timestep) {
        if (timestep < tuning_steps_ &&
            tuning_steps_ >= (int)BUCKET_CANDIDATES.size()) {
            tuning_idx_ = timestep % BUCKET_CANDIDATES.size();
            num_buckets_ = BUCKET_CANDIDATES[tuning_idx_];
        } else if (timestep == tuning_steps_) {
            double min_time = 1e9;
            for (size_t i = 0; i < BUCKET_CANDIDATES.size(); ++i) {
                if (candidate_times_[i] > 0 && candidate_times_[i] < min_time) {
                    min_time = candidate_times_[i];
                    num_buckets_ = BUCKET_CANDIDATES[i];
                }
            }
        }
    }

    const int n_, L_, vmax_;
    const double p_dec_, p_start_;
    const int steps_, num_threads_;

    // Car state, indexed by car id. deferred_start_ is the only one that
    // carries over between timesteps.
    std::vector<int> pos_, vel_, ln_;
    std::vector<char> deferred_start_;

    // Per-timestep scratch. char rather than bool because vector<bool> is
    // bit-packed, so neighbouring elements would share a byte and concurrent
    // writes would race.
    std::vector<char> ss_coin_, dec_coin_, should_change_lane_, new_deferred_;
    std::vector<int> new_v_;

    // Position-sorted car ids per lane, rebuilt after every state change, plus
    // each car's next car ahead in its own lane.
    std::vector<int> lane0_idx_, lane1_idx_, next_in_lane_;
    int lane0_size_ = 0, lane1_size_ = 0;

    // buckets_ holds the merged, sorted result. Threads scatter into their own
    // local_buckets_[tid] first so no two ever push_back into the same vector
    // (push_back is not atomic), and so each thread's writes stay off the
    // others' cache lines.
    LaneBuckets buckets_;
    std::vector<LaneBuckets> local_buckets_;

    int num_buckets_ = 256;  // starting guess, replaced by the tuner
    const int tuning_steps_;
    int tuning_idx_ = 0;
    std::vector<double> candidate_times_;

    std::vector<Car> cars_;  // reporting view, refreshed each timestep
};

}  // namespace

void executeSimulation(Params params, std::vector<Car> cars) {
    TrafficSim(params, std::move(cars)).run();
}
