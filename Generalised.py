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

def normalize_angle(angle):
    """Normalize angle to 0-360 range."""
    angle = angle % 360
    if angle < 0:
        angle += 360
    return angle

def calculate_die_angle(corners):
    """Calculate the orientation angle of a die from its corners."""
    dx = corners[1][0] - corners[0][0]
    dy = corners[1][1] - corners[0][1]
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    return normalize_angle(angle_deg)

def calculate_angle_diff(angle1, angle2):
    """Calculate the shortest angular difference between two angles."""
    angle1 = normalize_angle(angle1)
    angle2 = normalize_angle(angle2)
    diff = abs(angle2 - angle1)
    if diff > 180:
        diff = 360 - diff
    return diff


def calculate_stage_time(dist, stage_velocity, stage_acceleration):
    """Calculate stage movement time considering acceleration."""
    if dist == 0:
        return 0
    
    if stage_acceleration > 0 and stage_velocity > 0:
        t_acc = stage_velocity / stage_acceleration
        d_acc = 0.5 * stage_acceleration * t_acc**2
        
        if dist <= 2 * d_acc:
            stage_time = 2 * math.sqrt(dist / stage_acceleration)
        else:
            t_cruise = (dist - 2 * d_acc) / stage_velocity
            stage_time = 2 * t_acc + t_cruise
    else:
        stage_time = dist / stage_velocity if stage_velocity > 0 else 0
    
    return stage_time

def validate_path_time(path, die_angles, initial_angle, stage_velocity, stage_acceleration, camera_velocity):
    """Recalculate total time from path to validate."""
    if len(path) <= 1:
        return 0
    
    total_time = 0
    current_angle = initial_angle
    
    for i in range(1, len(path)):
        # Stage movement
        dist = distance(path[i-1], path[i])
        stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
        
        # Camera rotation - find which die this is
        die_idx = None
        for j, center in enumerate(die_angles):
            # die_angles is list of tuples (center, angle)
            if abs(path[i][0] - center[0]) < 0.01 and abs(path[i][1] - center[1]) < 0.01:
                die_idx = j
                break
        
        if die_idx is not None:
            target_angle = die_angles[die_idx][1]
            angle_diff = calculate_angle_diff(current_angle, target_angle)
            camera_time = angle_diff / camera_velocity if camera_velocity > 0 else 0
            current_angle = target_angle
        else:
            camera_time = 0
        
        segment_time = max(stage_time, camera_time)
        total_time += segment_time
    
    return total_time

def held_karp_tsp_milestone2(start, centers, die_angles, initial_angle, stage_velocity, stage_acceleration, camera_velocity):
    """Solve TSP for Milestone 2 using DP with camera rotation."""
    n = len(centers)
    
    if n == 0:
        return [start], 0
    
    if n == 1:
        dist = distance(start, centers[0])
        stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
        camera_time = calculate_angle_diff(initial_angle, die_angles[0]) / camera_velocity if camera_velocity > 0 else 0
        total_time = max(stage_time, camera_time)
        return [start, centers[0]], total_time
    
    # Precompute segment times
    segment_cache = {}
    
    def get_segment_time(from_idx, to_idx, from_angle):
        """Calculate time to move from one position to another."""
        cache_key = (from_idx, to_idx, round(from_angle, 6))
        if cache_key in segment_cache:
            return segment_cache[cache_key]
        
        if from_idx == 0:
            from_pos = start
        else:
            from_pos = centers[from_idx - 1]
        
        to_pos = centers[to_idx - 1]
        to_angle = die_angles[to_idx - 1]
        
        # Stage movement time
        dist = distance(from_pos, to_pos)
        stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
        
        # Camera rotation time
        angle_diff = calculate_angle_diff(from_angle, to_angle)
        camera_time = angle_diff / camera_velocity if camera_velocity > 0 else 0
        
        # Parallel operations - take max
        result = (max(stage_time, camera_time), to_angle)
        segment_cache[cache_key] = result
        return result
    
    # DP with angle tracking: dp[mask][i] = (min_time, prev_node, angle_at_i)
    dp = {}
    
    # Base case: direct from start to each die
    for i in range(1, n + 1):
        mask = 1 << (i - 1)
        segment_time, new_angle = get_segment_time(0, i, initial_angle)
        dp[(mask, i)] = (segment_time, 0, new_angle)
    
    # Fill DP table
    for num_visited in range(2, n + 1):
        for mask in range(1, 1 << n):
            if bin(mask).count('1') != num_visited:
                continue
            
            for i in range(1, n + 1):
                if not (mask & (1 << (i - 1))):
                    continue
                
                prev_mask = mask ^ (1 << (i - 1))
                min_time = float('inf')
                best_prev = -1
                best_angle = 0
                
                for j in range(1, n + 1):
                    if i == j or not (prev_mask & (1 << (j - 1))):
                        continue
                    
                    if (prev_mask, j) in dp:
                        prev_time, _, prev_angle = dp[(prev_mask, j)]
                        segment_time, new_angle = get_segment_time(j, i, prev_angle)
                        candidate_time = prev_time + segment_time
                        
                        if candidate_time < min_time:
                            min_time = candidate_time
                            best_prev = j
                            best_angle = new_angle
                
                if best_prev != -1:
                    dp[(mask, i)] = (min_time, best_prev, best_angle)
    
    # Find optimal ending
    full_mask = (1 << n) - 1
    min_total_time = float('inf')
    last_die = -1
    
    for i in range(1, n + 1):
        if (full_mask, i) in dp and dp[(full_mask, i)][0] < min_total_time:
            min_total_time = dp[(full_mask, i)][0]
            last_die = i
    
    # Reconstruct path
    path = []
    current_die = last_die
    current_mask = full_mask
    
    while current_die != 0:
        path.append(centers[current_die - 1])
        _, prev_die, _ = dp[(current_mask, current_die)]
        if prev_die == 0:
            break
        current_mask ^= (1 << (current_die - 1))
        current_die = prev_die
    
    path.reverse()
    path.insert(0, start)
    
    # Recalculate actual time from path for validation
    actual_time = 0
    current_angle = initial_angle
    for i in range(1, len(path)):
        dist = distance(path[i-1], path[i])
        stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
        
        # Find which die this is
        die_idx = None
        for j in range(len(centers)):
            if abs(path[i][0] - centers[j][0]) < 0.01 and abs(path[i][1] - centers[j][1]) < 0.01:
                die_idx = j
                break
        
        if die_idx is not None:
            target_angle = die_angles[die_idx]
            angle_diff = calculate_angle_diff(current_angle, target_angle)
            camera_time = angle_diff / camera_velocity if camera_velocity > 0 else 0
            current_angle = target_angle
        else:
            camera_time = 0
        
        segment_time = max(stage_time, camera_time)
        actual_time += segment_time
    
    return path, actual_time

def improved_greedy_milestone2(start, centers, die_angles, initial_angle, stage_velocity, stage_acceleration, camera_velocity):
    """Improved greedy algorithm that considers camera angle accumulation."""
    if len(centers) == 0:
        return [start], 0
    
    path = [start]
    current_pos = start
    current_angle = initial_angle
    total_time = 0
    unvisited = list(range(len(centers)))
    
    # Determine if camera or stage is the bottleneck
    avg_stage_dist = sum(distance(start, c) for c in centers) / len(centers)
    avg_stage_time = calculate_stage_time(avg_stage_dist, stage_velocity, stage_acceleration)
    avg_angle_diff = 180 / len(centers)  # Rough estimate
    avg_camera_time = avg_angle_diff / camera_velocity if camera_velocity > 0 else 0
    
    camera_dominant = avg_camera_time > avg_stage_time * 1.5
    
    while unvisited:
        best_score = float('inf')
        best_idx = None
        best_new_angle = 0
        best_segment_time = 0
        
        for idx in unvisited:
            die_center = centers[idx]
            die_angle = die_angles[idx]
            
            # Stage time
            dist = distance(current_pos, die_center)
            stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
            
            # Camera time
            angle_diff = calculate_angle_diff(current_angle, die_angle)
            camera_time = angle_diff / camera_velocity if camera_velocity > 0 else 0
            
            # Parallel - take max
            segment_time = max(stage_time, camera_time)
            
            # Scoring: prioritize camera angle when camera is slow
            if camera_dominant:
                # Weight angle difference heavily when camera is the bottleneck
                score = camera_time * 2.0 + stage_time * 0.5
            else:
                # Standard scoring - just use segment time
                score = segment_time
            
            if score < best_score:
                best_score = score
                best_idx = idx
                best_new_angle = die_angle
                best_segment_time = segment_time
        
        path.append(centers[best_idx])
        current_pos = centers[best_idx]
        current_angle = best_new_angle
        total_time += best_segment_time
        unvisited.remove(best_idx)
    
    return path, total_time

def solve_milestone2(testcase_num):
    """Solve Milestone 2."""
    input_file = f"TestCases/Milestone1/Input_Milestone1_Testcase{testcase_num}.json"
    
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        return None
    
    with open(input_file, "r") as f:
        data = json.load(f)
    
    start = data["InitialPosition"]
    initial_angle = data.get("InitialAngle", 0)
    stage_velocity = data["StageVelocity"]
    camera_velocity = data["CameraVelocity"]
    stage_acceleration = data.get("StageAcceleration", 0)
    dies = data["Dies"]
    
    centers = [get_die_center(die["Corners"]) for die in dies]
    die_angles = [calculate_die_angle(die["Corners"]) for die in dies]
    
    print(f"Milestone 2 TC{testcase_num}: {len(centers)} dies, InitAngle={initial_angle}°")
    print(f"  Stage: {stage_velocity} mm/ms (acc={stage_acceleration}), Camera: {camera_velocity} deg/ms")
    
    if len(centers) <= 15:
        path, total_time = held_karp_tsp_milestone2(
            start, centers, die_angles, initial_angle,
            stage_velocity, stage_acceleration, camera_velocity
        )
        algo = "DP"
    else:
        path, total_time = improved_greedy_milestone2(
            start, centers, die_angles, initial_angle,
            stage_velocity, stage_acceleration, camera_velocity
        )
        algo = "Improved Greedy"
    
    validated_time = 0
    current_angle = initial_angle
    print(f"\n  Path validation:")
    for i in range(1, len(path)):
        dist = distance(path[i-1], path[i])
        stage_time = calculate_stage_time(dist, stage_velocity, stage_acceleration)
        
        die_idx = None
        for j in range(len(centers)):
            if abs(path[i][0] - centers[j][0]) < 0.01 and abs(path[i][1] - centers[j][1]) < 0.01:
                die_idx = j
                break
        
        if die_idx is not None:
            target_angle = die_angles[die_idx]
            angle_diff = calculate_angle_diff(current_angle, target_angle)
            camera_time = angle_diff / camera_velocity if camera_velocity > 0 else 0
            current_angle = target_angle
        else:
            camera_time = 0
        
        segment_time = max(stage_time, camera_time)
        validated_time += segment_time
        
        if i <= 3 or i >= len(path) - 2: 
            print(f"    Step {i}: dist={dist:.3f}, stage={stage_time:.3f}, camera={camera_time:.3f}, max={segment_time:.3f}")
    
    print(f"  Computed time: {total_time:.3f}")
    print(f"  Validated time: {validated_time:.3f}")
    print(f"  Difference: {abs(total_time - validated_time):.6f}")
    
    output = {"TotalTime": round(validated_time, 3), "Path": path}
    output_file = f"TestCase_1_{testcase_num}.json"
    
    with open(output_file, "w") as f:
        json.dump(output, f)
    
    print(f"Test {testcase_num}: {algo}, Time={round(validated_time, 3)}ms → {output_file}\n")
    return output

def main():
    """Main function."""
    print("Milestone 2 Solution ===\n")
    
    for tc in [1, 2, 3, 4]:
        print(f"{'='*70}")
        solve_milestone2(tc)
    
    print(f"{'='*70}\nDone!")

if __name__ == "__main__":
    main()