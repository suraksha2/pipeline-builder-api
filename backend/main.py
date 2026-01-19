from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from collections import deque

# Initialize FastAPI app
app = FastAPI(
    title="Pipeline API",
    description="Backend service for VectorShift pipeline builder",
    version="1.0.0"
)

# CORS configuration for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models


class PipelineNode(BaseModel):
    id: str
    type: str
    position: Dict[str, float]
    data: Dict[str, Any]

class PipelineEdge(BaseModel):
    id: str
    source: str
    target: str
    sourceHandle: str = None
    targetHandle: str = None

class PipelineRequest(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]

class PipelineResponse(BaseModel):
    num_nodes: int
    num_edges: int
    is_dag: bool


# Graph Analysis Utilities

def check_dag(nodes: List[Dict], edges: List[Dict]) -> bool:
    """
    Determines if the pipeline graph is a Directed Acyclic Graph (DAG).
    
    Uses Kahn's algorithm for topological sorting:
    1. Calculate in-degree for each node
    2. Process nodes with zero in-degree
    3. If all nodes are processed, graph is acyclic
    
    Args:
        nodes: List of node dictionaries with 'id' field
        edges: List of edge dictionaries with 'source' and 'target' fields
    
    Returns:
        True if the graph is a valid DAG, False if it contains cycles
    """
    if not nodes:
        return True
    
    # Extract node IDs and build graph structure
    node_ids = {node['id'] for node in nodes}
    adjacency = {nid: [] for nid in node_ids}
    in_degree = {nid: 0 for nid in node_ids}
    
    # Populate adjacency list and in-degrees from edges
    for edge in edges:
        src, tgt = edge.get('source'), edge.get('target')
        if src in node_ids and tgt in node_ids:
            adjacency[src].append(tgt)
            in_degree[tgt] += 1
    
    # BFS with queue of zero in-degree nodes
    queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
    processed = 0
    
    while queue:
        node = queue.popleft()
        processed += 1
        
        for neighbor in adjacency[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    return processed == len(node_ids)


# API Endpoints


@app.get('/')
def health_check():
    """Health check endpoint"""
    return {'status': 'healthy', 'service': 'pipeline-api'}


@app.post('/pipelines/parse', response_model=PipelineResponse)
def parse_pipeline(pipeline: PipelineRequest) -> PipelineResponse:
    """
    Analyzes a pipeline and returns statistics.
    
    Calculates:
    - Total number of nodes
    - Total number of edges
    - Whether the pipeline forms a valid DAG
    """
    return PipelineResponse(
        num_nodes=len(pipeline.nodes),
        num_edges=len(pipeline.edges),
        is_dag=check_dag(pipeline.nodes, pipeline.edges)
    )
