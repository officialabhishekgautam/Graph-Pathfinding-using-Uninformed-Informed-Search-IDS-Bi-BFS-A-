import numpy as np
import pickle

# General Notes:
# - Update the provided file name (code_<RollNumber>.py) as per the instructions.
# - Do not change the function name, number of parameters or the sequence of parameters.
# - The expected output for each function is a path (list of node names)
# - Ensure that the returned path includes both the start node and the goal node, in the correct order.
# - If no valid path exists between the start and goal nodes, the function should return None.


# Algorithm: Iterative Deepening Search (IDS)

# Input:
#   - adj_matrix: Adjacency matrix representing the graph.
#   - start_node: The starting node in the graph.
#   - goal_node: The target node in the graph.

# Return:
#   - A list of node names representing the path from the start_node to the goal_node.
#   - If no path exists, the function should return None.

# Sample Test Cases:

#   Test Case 1:
#     - Start node: 1, Goal node: 2
#     - Return: [1, 7, 6, 2]

#   Test Case 2:
#     - Start node: 5, Goal node: 12
#     - Return: [5, 97, 98, 12]

#   Test Case 3:
#     - Start node: 12, Goal node: 49
#     - Return: None

#   Test Case 4:
#     - Start node: 4, Goal node: 12
#     - Return: [4, 6, 2, 9, 8, 5, 97, 98, 12]

def get_ids_path(adj_matrix, start_node, goal_node):
  def searchFun(node, depth, covered, path):
    path.append(node)
    if(node==goal_node):
      return(True)
    if(depth==0):
      path.pop()
      return(False)

    covered.add(node)
    for near, cost in enumerate(adj_matrix[node]):
      if(cost>0 and near not in covered):
        if(searchFun(near, depth - 1, covered, path)):
          return(True)

    path.pop()
    return(False)

  for depth in range(len(adj_matrix) + 1):
    covered=set()
    path=[]
    if(searchFun(start_node, depth, covered, path)):
      return(path)

  return(None)


# Algorithm: Bi-Directional Search

# Input:
#   - adj_matrix: Adjacency matrix representing the graph.
#   - start_node: The starting node in the graph.
#   - goal_node: The target node in the graph.

# Return:
#   - A list of node names representing the path from the start_node to the goal_node.
#   - If no path exists, the function should return None.

# Sample Test Cases:

#   Test Case 1:
#     - Start node: 1, Goal node: 2
#     - Return: [1, 7, 6, 2]

#   Test Case 2:
#     - Start node: 5, Goal node: 12
#     - Return: [5, 97, 98, 12]

#   Test Case 3:
#     - Start node: 12, Goal node: 49
#     - Return: None

#   Test Case 4:
#     - Start node: 4, Goal node: 12
#     - Return: [4, 6, 2, 9, 8, 5, 97, 98, 12]

from collections import deque

def get_bidirectional_search_path(adj_matrix, start_node, goal_node):
  n=len(adj_matrix)
  if(start_node==goal_node):
    return([start_node])

  forwardQueue=deque([start_node])
  backQueue=deque([goal_node])
    
  forwardCovered={start_node: None}
  backCovered={goal_node: None}
    
  while(forwardQueue and backQueue):
        
    forwardNode=forwardQueue.popleft()
    for near in range(n):
      if(adj_matrix[forwardNode][near] > 0 and near not in forwardCovered):
        forwardCovered[near]=forwardNode
        forwardQueue.append(near)
        if(near in backCovered):
          return(reconstructPath(near, forwardCovered, backCovered))

    backwardNode=backQueue.popleft()
    for near in range(n):
      if(adj_matrix[near][backwardNode] > 0 and near not in backCovered):
        backCovered[near]=backwardNode
        backQueue.append(near)
        if(near in forwardCovered):
          return(reconstructPath(near, forwardCovered, backCovered))
    
  return(None)

def reconstructPath(meetPoint, forwardCovered, backCovered):
  pathForward=[]
  node=meetPoint
  while node is not None:
    pathForward.append(node)
    node=forwardCovered[node]
    
  pathBackward=[]
  node=backCovered[meetPoint]
  while node is not None:
    pathBackward.append(node)
    node=backCovered[node]
    
  return(pathForward[::-1] + pathBackward)


# Algorithm: A* Search Algorithm

# Input:
#   - adj_matrix: Adjacency matrix representing the graph.
#   - node_attributes: Dictionary of node attributes containing x, y coordinates for heuristic calculations.
#   - start_node: The starting node in the graph.
#   - goal_node: The target node in the graph.

# Return:
#   - A list of node names representing the path from the start_node to the goal_node.
#   - If no path exists, the function should return None.

# Sample Test Cases:

#   Test Case 1:
#     - Start node: 1, Goal node: 2
#     - Return: [1, 7, 6, 2]

#   Test Case 2:
#     - Start node: 5, Goal node: 12
#     - Return: [5, 97, 28, 10, 12]

#   Test Case 3:
#     - Start node: 12, Goal node: 49
#     - Return: None

#   Test Case 4:
#     - Start node: 4, Goal node: 12
#     - Return: [4, 6, 27, 9, 8, 5, 97, 28, 10, 12]

import heapq
import math

def get_astar_search_path(adj_matrix, node_attributes, start_node, goal_node):
    def heuristic(node):
        x1, y1 = float(node_attributes[node]['x']), float(node_attributes[node]['y'])
        x2, y2 = float(node_attributes[goal_node]['x']), float(node_attributes[goal_node]['y'])
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    open=[(0, start_node, [start_node])]
    closed=set()
    gCosts={node: float('inf') for node in range(len(adj_matrix))}
    gCosts[start_node] = 0

    while open:
        fCosts, current_node, path = heapq.heappop(open)

        if(current_node == goal_node):
            return path

        closed.add(current_node)

        for neighbor in range(len(adj_matrix)):
            distance = adj_matrix[current_node][neighbor]
            if distance > 0 and neighbor not in closed:
                new_g_cost = gCosts[current_node] + distance
                if new_g_cost < gCosts[neighbor]:
                    gCosts[neighbor] = new_g_cost
                    fCosts = new_g_cost + heuristic(neighbor)
                    heapq.heappush(open, (fCosts, neighbor, path + [neighbor]))

    return(None)


# Algorithm: Bi-Directional Heuristic Search

# Input:
#   - adj_matrix: Adjacency matrix representing the graph.
#   - node_attributes: Dictionary of node attributes containing x, y coordinates for heuristic calculations.
#   - start_node: The starting node in the graph.
#   - goal_node: The target node in the graph.

# Return:
#   - A list of node names representing the path from the start_node to the goal_node.
#   - If no path exists, the function should return None.

# Sample Test Cases:

#   Test Case 1:
#     - Start node: 1, Goal node: 2
#     - Return: [1, 7, 6, 2]

#   Test Case 2:
#     - Start node: 5, Goal node: 12
#     - Return: [5, 97, 98, 12]

#   Test Case 3:
#     - Start node: 12, Goal node: 49
#     - Return: None

#   Test Case 4:
#     - Start node: 4, Goal node: 12
#     - Return: [4, 34, 33, 11, 32, 31, 3, 5, 97, 28, 10, 12]


import math
import heapq

def finddist(u, v, node_attributes):
    
    x1, y1 = node_attributes[u]['x'], node_attributes[u]['y']
    x2, y2 = node_attributes[v]['x'], node_attributes[v]['y']
    return(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))

def get_bidirectional_heuristic_search_path(adj_matrix, node_attributes, start_node, goal_node):
    
    if start_node == goal_node:
        return [start_node]

    def heuristic(w, u, v):
        return(finddist(u, w, node_attributes) + finddist(w, v, node_attributes))

    forwardQ = [(0 + heuristic(start_node, start_node, goal_node), 0, start_node, [start_node])]
    backwardQ = [(0 + heuristic(goal_node, goal_node, start_node), 0, goal_node, [goal_node])]

    forwardDist = {start_node: 0}
    backwardDist = {goal_node: 0}

    fvisited = {}
    bvisited = {}

    def expand(queue, distances, visited, other_visited, direction):
        _, current_dist, current_node, path = heapq.heappop(queue)

        if(current_node in visited):
            return(None)

        visited[current_node] = path

        if(current_node in other_visited):
            if(direction == "forward"):
                return(path + other_visited[current_node][::-1][1:])
            else:
                return(other_visited[current_node] + path[::-1][1:])

        for neighbor in range(len(adj_matrix)):
            if(adj_matrix[current_node][neighbor] > 0):  
                
                new_dist = current_dist + adj_matrix[current_node][neighbor]
                if(neighbor not in distances or new_dist < distances[neighbor]):
                    distances[neighbor] = new_dist
                    total_cost = new_dist + heuristic(neighbor, start_node, goal_node) if direction == "forward" else heuristic(neighbor, goal_node, start_node)
                    heapq.heappush(queue, (total_cost, new_dist, neighbor, path + [neighbor]))

        return(None)

    while(forwardQ and backwardQ):

        result=expand(forwardQ, forwardDist, fvisited, bvisited, "forward")
        if result:
            return(result)

        result=expand(backwardQ, backwardDist, bvisited, fvisited, "backward")
        if(result):
            return(result)

    return(None)

# Bonus Problem
 
# Input:
# - adj_matrix: A 2D list or numpy array representing the adjacency matrix of the graph.

# Return:
# - A list of tuples where each tuple (u, v) represents an edge between nodes u and v.
#   These are the vulnerable roads whose removal would disconnect parts of the graph.

# Note:
# - The graph is undirected, so if an edge (u, v) is vulnerable, then (v, u) should not be repeated in the output list.
# - If the input graph has no vulnerable roads, return an empty list [].

def bonus_problem(adj_matrix):
    
    n=len(adj_matrix)
    graph=[[] for _ in range(n)]
    connection=[]

    for i in range(n):
        for j in range(i + 1, n):
            if adj_matrix[i][j] != 0:
                graph[i].append(j)
                graph[j].append(i)

    disc=[-1]*n
    low=[-1]*n
    parent=[-1]*n
    time=[0]

    def dfs(u):
        disc[u]=low[u]=time[0]
        time[0]+=1

        for v in graph[u]:
            if(disc[v]==-1):
                parent[v]=u
                dfs(v)
                low[u]=min(low[u], low[v])
                if(low[v] > disc[u]):
                    connection.append((u, v))
            elif(v!=parent[u]):
                low[u]=min(low[u], disc[v])

    for i in range(n):
        if(disc[i]==-1):
            dfs(i)

    return(connection)



if __name__ == "__main__":
  adj_matrix = np.load('IIIT_Delhi.npy')
  with open('IIIT_Delhi.pkl', 'rb') as f:
    node_attributes = pickle.load(f)

  start_node = int(input("Enter the start node: "))
  end_node = int(input("Enter the end node: "))

  print(f'Iterative Deepening Search Path: {get_ids_path(adj_matrix,start_node,end_node)}')
  
  print(f'Bidirectional Search Path: {get_bidirectional_search_path(adj_matrix,start_node,end_node)}')

  print(f'A* Path: {get_astar_search_path(adj_matrix,node_attributes,start_node,end_node)}')
  print(f'Bidirectional Heuristic Search Path: {get_bidirectional_heuristic_search_path(adj_matrix,node_attributes,start_node,end_node)}')
  print(f'Bonus Problem: {bonus_problem(adj_matrix)}')
