#!/usr/bin/env python3
import numpy as np
import heapq


class Graph(object):
    # Initialize the matrix
    def __init__(self):
        self.grid = np.zeros((1, 1), dtype=bool)

    # Add edges
    def add_node(self, i, j):
        self.grid[i][j] = True

    def remove_existing_node(self, v):
        self.grid[v[0], v[1]] = False

    # Print the list
    def __str__(self):
        return str(self.grid)

    def size_nodes(self):
        return np.sum(np.sum(self.grid))/2

    def node_exists(self, v):
        return self.grid[v[0], v[1]] == True

    def get_all_nodes(self):
        return [(i, j) for i in range(self.grid.shape[0]) for j in range(self.grid.shape[1]) if self.grid[i, j] == 1]

    @staticmethod
    def shorter(d1, off1, d2, off2):
        # lengths are sums of 1 and 1.4: they are compared after rounding
        d1, d2 = round(d1, 6), round(d2, 6)
        return d1 < d2 or (d1 == d2 and off1 < off2)

    @staticmethod
    def heuristic(a, b):
        # length of the shortest path on the grid without obstacles, with steps of cost 1 and 1.4: every
        # shortest path then has the same total cost at all its vertices, and ties are decided by off_path
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return 1.4 * min(dx, dy) + abs(dx - dy)

    @staticmethod
    def is_goal_occupied(goal, other_paths):
        # Checks whether the goal node is occupied indefinitely in any other path
        for path in other_paths.values():
            if goal in path and path[goal][1] == float('infinity'):
                return True
        return False

    def a_star_with_constraints(self, start, goal, other_paths=None, u_max=1, previous_path=None):
        # Among paths of equal length, the one that keeps more vertices of previous_path (the last path of the
        # same robot) is chosen. The length and the time intervals of the vertices are not changed.
        previous_path = previous_path or {}
        rows, cols = len(self.grid), len(self.grid[0])

        goal_occupied = self.is_goal_occupied(goal, other_paths)

        # Initialize distances with infinity
        dist = [[float('inf')] * cols for _ in range(rows)]
        dist[start[0]][start[1]] = 0
        # number of steps to vertices outside previous_path, compared only between paths of equal length
        off_path = [[0] * cols for _ in range(rows)]

        # Initialize the 'time' dictionary for each valid cell in the grid
        time = {(i, j): [float('infinity'), float('infinity')] for i in range(rows) for j in range(cols) if
                self.grid[i, j] == 1}
        time[start][0] = 0

        # Predecessors to reconstruct the path
        predecessors = [[None] * cols for _ in range(rows)]

        # Closed list and number of paths of other robots
        closed_list = []
        other_paths = other_paths or []

        # Priority queue for A* (total estimated cost, current distance, current time, location)
        queue = [(round(self.heuristic(start, goal), 6), 0, 0, start)]
        heapq.heapify(queue)

        while queue:
            _, _, current_dist, current_node = heapq.heappop(queue)

            # Avoid reviewing nodes in the closed list
            if current_node in closed_list:
                continue
            closed_list.append(current_node)

            # Stop if you have reached the goal
            if current_node == goal:
                path = []

                # Path reconstruction with time intervals
                t0 = time[goal][1]
                tf = float('infinity')
                while current_node != start:
                    path.insert(0, (current_node, [t0, tf]))
                    t0 = time[current_node][0]
                    tf = time[current_node][1]
                    current_node = predecessors[current_node[0]][current_node[1]]

                # Add the starting node with the starting time
                path.insert(0, (start, [0, tf]))
                return dict(path)

            # Examine all neighbors
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nx, ny = current_node[0] + dx, current_node[1] + dy
                neighbor = (nx, ny)

                # Skip if neighbor is off the grid or inaccessible
                if not (0 <= nx < rows and 0 <= ny < cols) or self.grid[nx][ny] == 0:
                    continue

                # Calculate the cost for the neighbor and the arrival and departure time
                step_cost = 1.4 if dx != 0 and dy != 0 else 1
                new_dist = current_dist + step_cost
                new_off = off_path[current_node[0]][current_node[1]] + int(bool(previous_path) and neighbor not in previous_path)
                if not self.shorter(new_dist, new_off, dist[nx][ny], off_path[nx][ny]):
                    continue
                t0 = new_dist / u_max
                tf = float('infinity') if neighbor == goal else (new_dist + 1) / u_max

                # Checking time conflicts with other paths
                add = True
                for other_path in other_paths.values():
                    if neighbor in other_path and tf >= other_path[neighbor][0] and other_path[neighbor][1] >= t0:
                        add = False
                        break

                # Update if there are no conflicts and the distance is smaller
                if add:
                    dist[nx][ny] = new_dist
                    off_path[nx][ny] = new_off
                    time[neighbor] = [current_dist / u_max, new_dist / u_max]
                    predecessors[nx][ny] = current_node
                    total_cost = new_dist + self.heuristic(neighbor, goal)
                    heapq.heappush(queue, (round(total_cost, 6), new_off, new_dist, neighbor))

        # If the goal is occupied indefinitely, construct the path to the nearest node
        if goal_occupied:
            x_goal, y_goal = goal
            neighbors = [
                (x_goal + dx, y_goal + dy)
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
                if 0 <= x_goal + dx < rows and 0 <= y_goal + dy < cols and dist[x_goal + dx][y_goal + dy] < float('inf')
            ]

            closest_node = min(neighbors, key=lambda nodo: dist[nodo[0]][nodo[1]], default=None)

            path = []
            current_node = closest_node

            # Path reconstruction with time intervals
            t0 = time[closest_node][1]
            tf = float('infinity')
            while current_node != start:
                path.insert(0, (current_node, [t0, tf]))
                t0 = time[current_node][0]
                tf = time[current_node][1]
                current_node = predecessors[current_node[0]][current_node[1]]

            # Add the starting node with the starting time
            path.insert(0, (start, [0, tf]))
            return dict(path)

        # If there is no path, it returns an empty dictionary
        return {}