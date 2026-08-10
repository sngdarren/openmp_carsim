#include <assert.h>
#include <omp.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

#include "common.h"

namespace traffic_prng {
extern PRNG* engine;
}

void executeSimulation(Params params, std::vector<Car> cars) {
    const int n = params.n;
    const int L = params.L;
    const int vmax = params.vmax;
    const double p_dec = params.p_dec;
    const double p_start = params.p_start;
    const int steps = params.steps;

    const int num_threads = omp_get_max_threads();

    // Bucket candidates to test
    const std::vector<int> BUCKET_CANDIDATES = {64, 128, 256, 512, 1024};
    const int TUNING_STEPS = std::min(5, steps);  // Test during first 5 steps
    
    // Start with middle option
    int NUM_BUCKETS = 256;
    int best_buckets = NUM_BUCKETS;
    //double best_time = 1e9;
    
    // SoA layout
    std::vector<int> pos(n), vel(n), ln(n);
    for (int i = 0; i < n; ++i) {
        pos[i] = cars[i].position;
        vel[i] = cars[i].v;
        ln[i]  = cars[i].lane;
    }

    std::vector<char> ss_coin(n);
    std::vector<char> dec_coin(n);
    std::vector<char> deferred_start(n, 0);
    std::vector<char> should_change_lane(n, 0);
    std::vector<int> new_v(n);
    std::vector<char> new_deferred(n, 0);

    // Sorted indices for each lane
    std::vector<int> lane0_idx(n), lane1_idx(n);
    int lane0_size = 0, lane1_size = 0;

    // For each car: next car in same lane
    std::vector<int> next_in_lane(n);

    // Bucket structures - allocate for max bucket count
    const int MAX_BUCKETS = 1024;
    std::vector<std::vector<std::vector<int>>> buckets(
        2, std::vector<std::vector<int>>(MAX_BUCKETS)
    );
    
    // Thread-local buckets
    std::vector<std::vector<std::vector<std::vector<int>>>> local_buckets(
        num_threads, std::vector<std::vector<std::vector<int>>>(
            2, std::vector<std::vector<int>>(MAX_BUCKETS)
        )
    );

    // Pre-reserve space
    int est_per_bucket = (n / 64) + 100;  // Reserve for smallest bucket count
    for (int t = 0; t < num_threads; ++t) {
        for (int lane = 0; lane < 2; ++lane) {
            for (int b = 0; b < MAX_BUCKETS; ++b) {
                local_buckets[t][lane][b].reserve(est_per_bucket / num_threads + 10);
            }
        }
    }
    for (int lane = 0; lane < 2; ++lane) {
        for (int b = 0; b < MAX_BUCKETS; ++b) {
            buckets[lane][b].reserve(est_per_bucket);
        }
    }

    // Circular distance
    auto dist = [L](int from, int to) {
        int d = to - from;
        if (d <= 0) d += L;
        return d;
    };

    // Binary search helpers
    auto find_ahead_in_lane = [&](const int* lane_idx, int lane_size, int my_pos) -> std::pair<int, int> {
        if (lane_size == 0) return {L, -1};
        int lo = 0, hi = lane_size;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (pos[lane_idx[mid]] <= my_pos) lo = mid + 1;
            else hi = mid;
        }
        int ahead_idx = lo % lane_size;
        int ahead_car = lane_idx[ahead_idx];
        return {dist(my_pos, pos[ahead_car]), ahead_car};
    };

    auto find_behind_in_lane = [&](const int* lane_idx, int lane_size, int my_pos) -> std::pair<int, int> {
        if (lane_size == 0) return {L, -1};
        int lo = 0, hi = lane_size;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (pos[lane_idx[mid]] < my_pos) lo = mid + 1;
            else hi = mid;
        }
        int behind_idx = (lo - 1 + lane_size) % lane_size;
        int behind_car = lane_idx[behind_idx];
        return {dist(pos[behind_car], my_pos), behind_car};
    };

    auto pos_occupied_in_lane = [&](const int* lane_idx, int lane_size, int my_pos) -> bool {
        if (lane_size == 0) return false;
        int lo = 0, hi = lane_size;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (pos[lane_idx[mid]] < my_pos) lo = mid + 1;
            else hi = mid;
        }
        return (lo < lane_size && pos[lane_idx[lo]] == my_pos);
    };

    // Bucket sort function (uses current NUM_BUCKETS)
    auto do_bucket_sort = [&]() {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            
            // Clear local buckets
            for (int lane = 0; lane < 2; ++lane) {
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    local_buckets[tid][lane][b].clear();
                }
            }
            #pragma omp barrier

            // Distribute to local buckets
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int lane = ln[i];
                int bucket_id = (long long)pos[i] * NUM_BUCKETS / L;
                local_buckets[tid][lane][bucket_id].push_back(i);
            }

            // Merge and sort
            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < 2 * NUM_BUCKETS; ++idx) {
                int lane = idx / NUM_BUCKETS;
                int b = idx % NUM_BUCKETS;
                
                buckets[lane][b].clear();
                for (int t = 0; t < num_threads; ++t) {
                    for (int car : local_buckets[t][lane][b]) {
                        buckets[lane][b].push_back(car);
                    }
                }
                
                std::sort(buckets[lane][b].begin(), buckets[lane][b].end(),
                    [&](int a, int b_idx) { return pos[a] < pos[b_idx]; });
            }

            // Concatenate
            #pragma omp single
            {
                lane0_size = 0;
                lane1_size = 0;
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    for (int car : buckets[0][b]) lane0_idx[lane0_size++] = car;
                    for (int car : buckets[1][b]) lane1_idx[lane1_size++] = car;
                }
            }

            // Build next pointers
            #pragma omp for schedule(static)
            for (int j = 0; j < lane0_size; ++j) {
                next_in_lane[lane0_idx[j]] = lane0_idx[(j + 1) % lane0_size];
            }
            #pragma omp for schedule(static)
            for (int j = 0; j < lane1_size; ++j) {
                next_in_lane[lane1_idx[j]] = lane1_idx[(j + 1) % lane1_size];
            }
        }
    };

    // Initial bucket sort
    do_bucket_sort();

    // Track timing for tuning
    int tuning_idx = 0;
    std::vector<double> candidate_times(BUCKET_CANDIDATES.size(), 0.0);

    for (int timestep = 0; timestep < steps; ++timestep) {
        
        // During tuning phase, cycle through bucket candidates
        if (timestep < TUNING_STEPS && TUNING_STEPS >= (int)BUCKET_CANDIDATES.size()) {
            tuning_idx = timestep % BUCKET_CANDIDATES.size();
            NUM_BUCKETS = BUCKET_CANDIDATES[tuning_idx];
        } else if (timestep == TUNING_STEPS) {
            // Tuning complete - pick best
            double min_time = 1e9;
            for (size_t i = 0; i < BUCKET_CANDIDATES.size(); ++i) {
                if (candidate_times[i] > 0 && candidate_times[i] < min_time) {
                    min_time = candidate_times[i];
                    best_buckets = BUCKET_CANDIDATES[i];
                }
            }
            NUM_BUCKETS = best_buckets;
        }
        
        double step_start = omp_get_wtime();

        // PRNG (sequential)
        for (int i = 0; i < n; ++i) {
            ss_coin[i]  = flip_coin(p_start, traffic_prng::engine);
            dec_coin[i] = flip_coin(p_dec, traffic_prng::engine);
        }

        // SINGLE PARALLEL REGION
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();

            // ===== LANE CHANGE DECISIONS =====
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int my_lane = ln[i];
                int my_pos_val = pos[i];
                int my_v = vel[i];
                
                const int* other_lane_idx = (my_lane == 0) ? lane1_idx.data() : lane0_idx.data();
                int my_lane_size = (my_lane == 0) ? lane0_size : lane1_size;
                int other_lane_size = (my_lane == 0) ? lane1_size : lane0_size;

                int d2 = L;
                if (my_lane_size > 1) {
                    d2 = dist(my_pos_val, pos[next_in_lane[i]]);
                }

                bool pos_empty = !pos_occupied_in_lane(other_lane_idx, other_lane_size, my_pos_val);
                
                if (!pos_empty || my_v < d2) {
                    should_change_lane[i] = 0;
                    continue;
                }

                auto [d3, ahead_car] = find_ahead_in_lane(other_lane_idx, other_lane_size, my_pos_val);

                if (d2 >= d3) {
                    should_change_lane[i] = 0;
                    continue;
                }

                auto [d0, behind_car] = find_behind_in_lane(other_lane_idx, other_lane_size, my_pos_val);
                int v0 = (behind_car >= 0) ? vel[behind_car] : 0;

                should_change_lane[i] = (d0 > v0) ? 1 : 0;
            }

            // ===== APPLY LANE CHANGES =====
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                if (should_change_lane[i]) {
                    ln[i] = 1 - ln[i];
                }
            }

            // ===== BUCKET SORT (after lane changes) =====
            for (int lane = 0; lane < 2; ++lane) {
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    local_buckets[tid][lane][b].clear();
                }
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int lane = ln[i];
                int bucket_id = (long long)pos[i] * NUM_BUCKETS / L;
                local_buckets[tid][lane][bucket_id].push_back(i);
            }

            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < 2 * NUM_BUCKETS; ++idx) {
                int lane = idx / NUM_BUCKETS;
                int b = idx % NUM_BUCKETS;
                
                buckets[lane][b].clear();
                for (int t = 0; t < num_threads; ++t) {
                    for (int car : local_buckets[t][lane][b]) {
                        buckets[lane][b].push_back(car);
                    }
                }
                
                std::sort(buckets[lane][b].begin(), buckets[lane][b].end(),
                    [&](int a, int b_idx) { return pos[a] < pos[b_idx]; });
            }

            #pragma omp single
            {
                lane0_size = 0;
                lane1_size = 0;
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    for (int car : buckets[0][b]) lane0_idx[lane0_size++] = car;
                    for (int car : buckets[1][b]) lane1_idx[lane1_size++] = car;
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < lane0_size; ++j) {
                next_in_lane[lane0_idx[j]] = lane0_idx[(j + 1) % lane0_size];
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < lane1_size; ++j) {
                next_in_lane[lane1_idx[j]] = lane1_idx[(j + 1) % lane1_size];
            }

            // ===== VELOCITY RULES =====
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int v = vel[i];
                int my_lane_size = (ln[i] == 0) ? lane0_size : lane1_size;
                
                int d = L;
                int v_next = 0;
                if (my_lane_size > 1) {
                    int next_car = next_in_lane[i];
                    d = dist(pos[i], pos[next_car]);
                    v_next = vel[next_car];
                }

                bool modified_by_rule_2 = false;
                bool skip_to_step_4 = false;
                bool skip_rule_3 = false;
                bool def = false;

                if (deferred_start[i]) {
                    v = 1;
                    skip_rule_3 = true;
                } else if (v == 0 && d > 1) {
                    if (ss_coin[i]) {
                        // 1(b)(i)
                    } else {
                        v = 0;
                        def = true;
                        skip_to_step_4 = true;
                    }
                }

                if (!skip_to_step_4) {
                    if (d <= v && (v < v_next || v < 2)) {
                        v = d - 1;
                        modified_by_rule_2 = true;
                    } else if (d <= v && v >= v_next && v >= 2) {
                        v = std::min(d - 1, v - 2);
                        modified_by_rule_2 = true;
                    } else if (v < d && d <= 2 * v && v >= v_next) {
                        v = v - (v - v_next) / 2;
                        modified_by_rule_2 = true;
                    }

                    if (!modified_by_rule_2 && !skip_rule_3) {
                        if (v < vmax && v + 1 < d) {
                            v = v + 1;
                        }
                    }

                    if (v > 0 && dec_coin[i]) {
                        v = v - 1;
                    }
                }

                new_v[i] = (v < 0) ? 0 : v;
                new_deferred[i] = def;
            }

            // ===== APPLY VELOCITY + POSITION =====
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                vel[i] = new_v[i];
                deferred_start[i] = new_deferred[i];
                int np = pos[i] + vel[i];
                if (np >= L) np -= L;
                pos[i] = np;
            }

            // ===== BUCKET SORT (after position update) =====
            for (int lane = 0; lane < 2; ++lane) {
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    local_buckets[tid][lane][b].clear();
                }
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int lane = ln[i];
                int bucket_id = (long long)pos[i] * NUM_BUCKETS / L;
                local_buckets[tid][lane][bucket_id].push_back(i);
            }

            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < 2 * NUM_BUCKETS; ++idx) {
                int lane = idx / NUM_BUCKETS;
                int b = idx % NUM_BUCKETS;
                
                buckets[lane][b].clear();
                for (int t = 0; t < num_threads; ++t) {
                    for (int car : local_buckets[t][lane][b]) {
                        buckets[lane][b].push_back(car);
                    }
                }
                
                std::sort(buckets[lane][b].begin(), buckets[lane][b].end(),
                    [&](int a, int b_idx) { return pos[a] < pos[b_idx]; });
            }

            #pragma omp single
            {
                lane0_size = 0;
                lane1_size = 0;
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    for (int car : buckets[0][b]) lane0_idx[lane0_size++] = car;
                    for (int car : buckets[1][b]) lane1_idx[lane1_size++] = car;
                }
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < lane0_size; ++j) {
                next_in_lane[lane0_idx[j]] = lane0_idx[(j + 1) % lane0_size];
            }

            #pragma omp for schedule(static)
            for (int j = 0; j < lane1_size; ++j) {
                next_in_lane[lane1_idx[j]] = lane1_idx[(j + 1) % lane1_size];
            }

        } // END PARALLEL REGION

        double step_end = omp_get_wtime();
        
        // Record timing during tuning phase
        if (timestep < TUNING_STEPS) {
            candidate_times[tuning_idx] += (step_end - step_start);
        }

        // Write back for reporting
        for (int i = 0; i < n; ++i) {
            cars[i].position = pos[i];
            cars[i].v        = vel[i];
            cars[i].lane     = ln[i];
        }

        reportResult(cars, timestep);
    }

    reportFinalResult(cars);
}
