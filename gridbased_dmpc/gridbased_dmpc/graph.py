import numpy as np
import heapq


class Graph:
    """
    Classe per rappresentare un grafo basato su una griglia.
    """

    def __init__(self):
        """
        Inizializza una griglia vuota con un unico nodo.
        """
        self.grid = np.zeros((1, 1), dtype=bool)

    def add_node(self, i, j):
        """
        Aggiunge un nodo alla griglia.
        :param i: Coordinata x
        :param j: Coordinata y
        """
        self.grid[i][j] = True

    def remove_existing_node(self, v):
        """
        Rimuove un nodo dalla griglia.
        :param v: Tuple con coordinate (i, j)
        """
        self.grid[v[0], v[1]] = False

    def __str__(self):
        """
        Rappresentazione della griglia come stringa.
        """
        return str(self.grid)

    def size_nodes(self):
        """
        Ritorna il numero di nodi nella griglia.
        """
        return np.sum(self.grid)

    def node_exists(self, v):
        """
        Controlla se un nodo esiste nella griglia.
        :param v: Tuple con coordinate (i, j)
        """
        return self.grid[v[0], v[1]]

    def get_all_nodes(self):
        """
        Ritorna tutti i nodi presenti nella griglia.
        """
        return [(i, j) for i in range(self.grid.shape[0]) for j in range(self.grid.shape[1]) if self.grid[i, j]]

    @staticmethod
    def heuristic(a, b):
        """
        Calcola la distanza euclidea tra due nodi.
        :param a: Nodo di partenza
        :param b: Nodo di destinazione
        """
        return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    @staticmethod
    def is_goal_occupied(goal, other_paths):
        """
        Verifica se il nodo di destinazione è occupato da altri percorsi.
        :param goal: Nodo di destinazione
        :param other_paths: Altri percorsi
        """
        for path in other_paths.values():
            if goal in path and path[goal][1] == float('infinity'):
                return True
        return False

    def a_star_with_constraints(self, start, goal, other_paths=None, u_max=1):
        """
        Esegue l'algoritmo A* con vincoli per trovare un percorso.
        :param start: Nodo di partenza
        :param goal: Nodo di destinazione
        :param other_paths: Percorsi di altri robot
        :param u_max: Velocità massima
        """
        rows, cols = len(self.grid), len(self.grid[0])
        other_paths = other_paths or {}
        goal_occupied = self.is_goal_occupied(goal, other_paths)

        dist = [[float('inf')] * cols for _ in range(rows)]
        dist[start[0]][start[1]] = 0

        time = {(i, j): [float('infinity'), float('infinity')] for i in range(rows) for j in range(cols) if self.grid[i, j]}
        time[start] = [0, float('infinity')]

        predecessors = [[None] * cols for _ in range(rows)]
        closed_list = []

        queue = [(0 + self.heuristic(start, goal), 0, start)]
        heapq.heapify(queue)

        while queue:
            _, current_dist, current_node = heapq.heappop(queue)

            if current_node in closed_list:
                continue
            closed_list.append(current_node)

            if current_node == goal:
                path = []
                t0 = time[goal][1]
                tf = float('infinity')
                while current_node != start:
                    path.insert(0, (current_node, [t0, tf]))
                    t0 = time[current_node][0]
                    tf = time[current_node][1]
                    current_node = predecessors[current_node[0]][current_node[1]]
                path.insert(0, (start, [0, tf]))
                return dict(path)

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nx, ny = current_node[0] + dx, current_node[1] + dy
                neighbor = (nx, ny)

                if not (0 <= nx < rows and 0 <= ny < cols) or not self.grid[nx][ny]:
                    continue

                step_cost = 1.4 if dx != 0 and dy != 0 else 1
                new_dist = current_dist + step_cost
                if new_dist >= dist[nx][ny]:
                    continue

                t0 = new_dist / u_max
                tf = float('infinity') if neighbor == goal else (new_dist + 1) / u_max

                add = True
                for other_path in other_paths.values():
                    if neighbor in other_path and tf >= other_path[neighbor][0] and other_path[neighbor][1] >= t0:
                        add = False
                        break

                if add and new_dist < dist[nx][ny]:
                    dist[nx][ny] = new_dist
                    time[neighbor] = [current_dist / u_max, new_dist / u_max]
                    predecessors[nx][ny] = current_node
                    total_cost = new_dist + self.heuristic(neighbor, goal)
                    heapq.heappush(queue, (total_cost, new_dist, neighbor))

        if goal_occupied:
            neighbors = [
                (goal[0] + dx, goal[1] + dy)
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
                if 0 <= goal[0] + dx < rows and 0 <= goal[1] + dy < cols and dist[goal[0] + dx][goal[1] + dy] < float('inf')
            ]
            closest_node = min(neighbors, key=lambda node: dist[node[0]][node[1]], default=None)

            path = []
            current_node = closest_node
            t0 = time[closest_node][1]
            tf = float('infinity')
            while current_node != start:
                path.insert(0, (current_node, [t0, tf]))
                t0 = time[current_node][0]
                tf = time[current_node][1]
                current_node = predecessors[current_node[0]][current_node[1]]
            path.insert(0, (start, [0, tf]))
            return dict(path)

        return {}

