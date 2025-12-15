import json
import math
import os

def get_die_center(corners):
    """Calculate center of a die from its corners."""
    x = sum(c[0] for c in corners) / 4
    y = sum(c[1] for c in corners) / 4
    return [round(x, 3), round(y, 3)]

def distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

def held_karp_tsp(start, centers):
    """
    Solve TSP using Dynamic Programming (Held-Karp algorithm).
    Returns the optimal path and total distance.
   
    Time Complexity: O(n² * 2^n)
    Space Complexity: O(n * 2^n)
    """
    n = len(centers)
   
    # Handle edge cases
    if n == 0:
        return [start], 0
    if n == 1:
        dist = distance(start, centers[0])
        return [start, centers[0]], dist
   
    # Create a list of all points including start
    points = [start] + centers
   
    # Precompute all distances
    dist_matrix = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j:
                dist_matrix[i][j] = distance(points[i], points[j])
   
    # DP table: dp[mask][i] = (min_dist, prev_node)
    # mask represents the set of visited nodes (excluding start)
    # i is the current node (1 to n, where 0 is start)
    dp = {}
   
    # Base case: direct paths from start to each die
    for i in range(1, n + 1):
        mask = 1 << (i - 1)  # Only die i is visited
        dp[(mask, i)] = (dist_matrix[0][i], 0)
   
    # Fill DP table for increasing subset sizes
    for num_visited in range(2, n + 1):
        # Iterate through all subsets of size num_visited
        for mask in range(1, 1 << n):
            if bin(mask).count('1') != num_visited:
                continue
           
            # Try ending at each die in the subset
            for i in range(1, n + 1):
                if not (mask & (1 << (i - 1))):
                    continue
               
                # Remove die i from the subset
                prev_mask = mask ^ (1 << (i - 1))
               
                # Find the best previous die to come from
                min_dist = float('inf')
                best_prev = -1
               
                for j in range(1, n + 1):
                    if i == j or not (prev_mask & (1 << (j - 1))):
                        continue
                   
                    if (prev_mask, j) in dp:
                        candidate_dist = dp[(prev_mask, j)][0] + dist_matrix[j][i]
                        if candidate_dist < min_dist:
                            min_dist = candidate_dist
                            best_prev = j
               
                if best_prev != -1:
                    dp[(mask, i)] = (min_dist, best_prev)
   
    # Find the optimal ending die
    full_mask = (1 << n) - 1
    min_total_dist = float('inf')
    last_die = -1
   
    for i in range(1, n + 1):
        if (full_mask, i) in dp:
            if dp[(full_mask, i)][0] < min_total_dist:
                min_total_dist = dp[(full_mask, i)][0]
                last_die = i
   
    # Reconstruct the path
    path = []
    current_die = last_die
    current_mask = full_mask
   
    while current_die != 0:
        path.append(centers[current_die - 1])
        _, prev_die = dp[(current_mask, current_die)]
        if prev_die == 0:
            break
        current_mask ^= (1 << (current_die - 1))
        current_die = prev_die
   
    path.reverse()
    path.insert(0, start)
   
    return path, min_total_dist

def solve_milestone1(testcase_num):
    """Solve Milestone 1 using Dynamic Programming."""
    input_file = f"TestCases/Milestone1/Input_Milestone1_Testcase{testcase_num}.json"
   
    # Check if file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        return None
   
    with open(input_file, "r") as f:
        data = json.load(f)
   
    start = data["InitialPosition"]
    speed = data["StageVelocity"]
    dies = data["Dies"]
   
    centers = [get_die_center(die["Corners"]) for die in dies]
   
    print(f"Processing {len(centers)} dies using Dynamic Programming (Held-Karp)...")
   
    # Use DP for optimal solution
    if len(centers) <= 20:  # DP is feasible up to ~20 dies
        path, total_dist = held_karp_tsp(start, centers)
        algorithm = "Dynamic Programming (Optimal)"
    else:
        # For very large instances, fall back to greedy
        print(f"Warning: {len(centers)} dies is too large for DP. Using greedy instead.")
        path, total_dist = greedy_path(start, centers)
        algorithm = "Greedy (DP too large)"
   
    total_time = total_dist / speed
   
    output = {
        "TotalTime": round(total_time, 3),
        "Path": path
    }
   
    output_file = f"TestCase_1_{testcase_num}.json"
   
    with open(output_file, "w") as f:
        json.dump(output, f)
   
    print(f"\n=== Milestone 1 Test Case {testcase_num} ===")
    print(f"Output saved to: {output_file}")
    print(f"Dies: {len(centers)}, Algorithm: {algorithm}")
    print(f"Total Distance: {round(total_dist, 3)} units")
    print(f"Total Time: {round(total_time, 3)} ms")
   
    return output

def greedy_path(start, centers):
    """Greedy path finding (fallback for large instances)."""
    path = [start]
    current = start
    total_dist = 0
    unvisited = centers.copy()
   
    while unvisited:
        closest = min(unvisited, key=lambda p: distance(current, p))
        total_dist += distance(current, closest)
        path.append(closest)
        current = closest
        unvisited.remove(closest)
   
    return path, total_dist

def main():
    """Main function to process test cases."""
    print("=== Milestone 1 - Dynamic Programming Solution ===\n")
   
    # Process all test cases
    testcases = [1, 2, 3, 4]
    for testcase_num in testcases:
        print(f"\n{'='*60}")
        solve_milestone1(testcase_num)
   
    print(f"\n{'='*60}")
    print("All test cases processed successfully!")

if __name__ == "__main__":
    main()