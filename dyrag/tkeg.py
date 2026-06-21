from typing import Dict, List, Optional, Set, Tuple
import networkx as nx
from ._utils import logger


def compute_tkeg_edge_weight(p_nli: float, time_decay: float = 1.0) -> float:
    """TKEG edge weight = P_NLI * time_decay.

    Represents epistemic confidence that v_old is superseded by v_new.
    """
    return p_nli * time_decay


class TKEGraph:
    """Temporal Knowledge Evolution Graph (TKEG) with TESM belief propagation.

    Directed acyclic graph G = (V, E, W) where:
    - v_i ∈ V: document node with content c_i and timestamp t_i
    - e(v_old → v_new) ∈ E: oriented supersession edge
    - w ∈ W: epistemic weight from NLI contradiction probability

    Structural validity of an older node attenuates based on supremum
    of contradiction probabilities along forward paths to topological frontier.

    TESM (Temporal Epistemic State Machine): The graph supports Sum-Product
    belief propagation to iteratively refine epistemic validity estimates
    across the temporal topology.
    """

    def __init__(self):
        self._graph = nx.DiGraph()
        self._node_data: Dict[str, Dict] = {}
        self._frontier: Set[str] = set()
        self._beliefs: Dict[str, float] = {}
        self._lambda_buf: Dict[str, Dict[str, float]] = {}
        self._pi_buf: Dict[str, Dict[str, float]] = {}

    # ---- Node operations ----

    def add_document(self, doc_id: str, content: str, timestamp: str,
                     metadata: Optional[Dict] = None) -> bool:
        """Add or update a document node."""
        self._graph.add_node(doc_id)
        self._node_data[doc_id] = {
            "content": content,
            "timestamp": timestamp,
            **(metadata or {}),
        }
        self._frontier.add(doc_id)
        self._beliefs[doc_id] = 1.0
        return True

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self._node_data

    def get_document(self, doc_id: str) -> Optional[Dict]:
        return self._node_data.get(doc_id)

    def get_all_documents(self) -> Dict[str, Dict]:
        return dict(self._node_data)

    def get_frontier(self) -> List[str]:
        """Return current frontier nodes (latest in each chain)."""
        return list(self._frontier)

    # ---- Edge operations ----

    def add_supersession(self, old_id: str, new_id: str,
                         p_nli: float, time_decay: float = 1.0) -> bool:
        """Add directed edge old → new with epistemic weight.

        Args:
            old_id: Superseded document node
            new_id: Superseding document node
            p_nli: NLI contradiction probability
            time_decay: Optional time decay factor

        Returns:
            True if edge added
        """
        if old_id not in self._graph or new_id not in self._graph:
            logger.warning(f"Cannot add supersession: nodes missing ({old_id} → {new_id})")
            return False

        weight = compute_tkeg_edge_weight(p_nli, time_decay)
        self._graph.add_edge(old_id, new_id, weight=weight, p_nli=p_nli)
        self._frontier.discard(old_id)
        self._frontier.add(new_id)

        if old_id not in self._lambda_buf:
            self._lambda_buf[old_id] = {}
        if new_id not in self._pi_buf:
            self._pi_buf[new_id] = {}
        return True

    def has_edge(self, src: str, dst: str) -> bool:
        return self._graph.has_edge(src, dst)

    def get_edge_weight(self, src: str, dst: str) -> Optional[float]:
        if self._graph.has_edge(src, dst):
            return self._graph.edges[src, dst].get("weight")
        return None

    def get_supersession_chain(self, doc_id: str) -> List[str]:
        """Return forward chain from doc_id along supersession edges."""
        chain = [doc_id]
        current = doc_id
        while True:
            successors = list(self._graph.successors(current))
            if not successors:
                break
            current = successors[0]
            chain.append(current)
        return chain

    # ---- Sum-Product Belief Propagation (TESM) ----

    def _init_tesm_buffers(self):
        """Initialize TESM belief buffers for all nodes."""
        for node in self._graph.nodes():
            if node not in self._beliefs:
                self._beliefs[node] = 1.0
            if node not in self._lambda_buf:
                self._lambda_buf[node] = {}
            if node not in self._pi_buf:
                self._pi_buf[node] = {}
            for child in self._graph.successors(node):
                self._lambda_buf[node].setdefault(child, 1.0)
            for parent in self._graph.predecessors(node):
                self._pi_buf[node].setdefault(parent, 1.0)

    def _lambda_message(self, child: str, parent: str) -> float:
        """Lambda message: child → parent.

        Represents the evidence from child node that parent has been contradicted.
        L_lambda(child→parent) = p_nli(child|parent) * product of lambda from child's successors
        For frontier nodes (no successors), lambda = 1.0.
        """
        p_nli = self._graph.edges[parent, child].get("p_nli", 0.0)
        successors = list(self._graph.successors(child))

        if not successors:
            lambda_child = 1.0
        else:
            lambda_child = 1.0
            for succ in successors:
                lambda_child *= self._lambda_buf[child].get(succ, 1.0)

        return p_nli * lambda_child

    def _pi_message(self, parent: str, child: str) -> float:
        """Pi message: parent → child.

        Represents the belief that parent node remains valid given all evidence.
        L_pi(parent→child) = belief(parent) / lambda_message(child→parent)
        """
        belief_parent = self._beliefs.get(parent, 1.0)
        lambda_m = self._lambda_buf[child].get(parent, 0.0)
        if lambda_m > 1e-9:
            return belief_parent / lambda_m
        return belief_parent

    def run_sum_product(self, max_iter: int = 20, tol: float = 1e-6) -> Dict[str, float]:
        """Run Sum-Product belief propagation on the TKEG (TESM).

        Iteratively refines epistemic validity beliefs by passing lambda and pi
        messages along directed supersession edges. The algorithm converges when
        maximum belief change falls below tolerance or max iterations reached.

        TESM epistemic state update per node:
            belief(v) = prior(v) * product(lambda_u→v for u in predecessors)
                        * product(pi_w→v for w in successors)

        Where prior is the initial evidence (1.0 for non-retracted docs).

        Args:
            max_iter: Maximum number of belief propagation iterations
            tol: Convergence tolerance on max belief change

        Returns:
            {node_id: belief} dictionary of converged epistemic beliefs
        """
        self._init_tesm_buffers()

        for node in self._graph.nodes():
            self._beliefs[node] = 1.0

        for iteration in range(max_iter):
            beliefs_old = dict(self._beliefs)

            for node in nx.topological_sort(self._graph):
                predecessors = list(self._graph.predecessors(node))
                successors = list(self._graph.successors(node))

                lambda_prod = 1.0
                for pred in predecessors:
                    lam = self._lambda_buf[pred].get(node, 0.0)
                    lambda_prod *= (lam if lam > 0 else 1e-9)

                pi_prod = 1.0
                for succ in successors:
                    pi = self._pi_buf[node].get(succ, 1.0)
                    pi_prod *= pi

                self._beliefs[node] = lambda_prod * pi_prod

            max_change = max(
                abs(self._beliefs[n] - beliefs_old.get(n, 0.0))
                for n in self._graph.nodes()
            )
            if max_change < tol:
                logger.info(f"TESM converged after {iteration + 1} iterations (tol={tol})")
                break

        for node in self._graph.nodes():
            self._beliefs[node] = max(0.0, min(1.0, self._beliefs[node]))

        return dict(self._beliefs)

    def get_tesm_belief(self, doc_id: str) -> float:
        """Get TESM epistemic belief for a specific document node."""
        return self._beliefs.get(doc_id, 1.0)

    def get_all_beliefs(self) -> Dict[str, float]:
        """Get all TESM epistemic beliefs."""
        return dict(self._beliefs)

    def get_epd_path_data(self, doc_id: str, query_timestamp: str) -> Tuple[List[float], List[float]]:
        """Extract EPD path data for a document: path influences and time deltas.

        For each directed path from doc_id to a frontier node, computes:
        - path_influence: product of NLI probabilities along the path
        - path_delta_t: time difference from doc_id to the frontier node

        This data feeds into TDCREngine.score_document_epd() for graph-topology-
        aware epistemic propagation decay scoring.

        Args:
            doc_id: Source document node
            query_timestamp: Query temporal anchor for delta_t calculation

        Returns:
            (path_influences, path_time_deltas) lists of equal length
        """
        if doc_id not in self._node_data:
            return [], []

        doc_ts = self._node_data[doc_id].get("timestamp", "static")

        try:
            def _parse(ts: str):
                import datetime
                from dateutil import parser as dp

                if ts == "static" or not ts:
                    return None
                if len(ts) == 4:
                    return datetime.datetime(int(ts), 1, 1)
                elif len(ts) == 7:
                    y, m = ts.split("-")
                    return datetime.datetime(int(y), int(m), 1)
                elif len(ts) == 10:
                    y, m, d = ts.split("-")
                    return datetime.datetime(int(y), int(m), int(d))
                return dp.parse(ts)

            q_ts = _parse(query_timestamp)
            doc_dt = _parse(doc_ts)
        except Exception:
            q_ts = None
            doc_dt = None

        influences = []
        deltas = []

        for frontier_node in self._frontier:
            if frontier_node == doc_id:
                continue
            try:
                for path in nx.all_simple_paths(self._graph, doc_id, frontier_node):
                    path_influence = 1.0
                    for u, v in zip(path, path[1:]):
                        path_influence *= self._graph.edges[u, v].get("p_nli", 0.0)

                    path_end_ts = self._node_data.get(frontier_node, {}).get("timestamp", None)
                    if q_ts is not None and doc_dt is not None and path_end_ts:
                        try:
                            end_dt = _parse(path_end_ts)
                            if end_dt is not None:
                                delta_days = (q_ts - end_dt).days
                                influences.append(path_influence)
                                deltas.append(float(max(0, delta_days)))
                        except Exception:
                            continue
                    else:
                        influences.append(path_influence)
                        deltas.append(365.0)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        return influences, deltas

    # ---- Query ----

    def get_contradiction_path_probability(self, old_id: str, new_id: str) -> float:
        """Compute maximal contradiction probability along any path old→new."""
        try:
            max_p = 0.0
            for path in nx.all_simple_paths(self._graph, old_id, new_id):
                path_p = 1.0
                for u, v in zip(path, path[1:]):
                    path_p *= self._graph.edges[u, v].get("p_nli", 0)
                max_p = max(max_p, path_p)
            return max_p
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return 0.0

    def get_structural_validity(self, doc_id: str) -> float:
        """Compute residual validity of a node (1 - max contradiction along paths to frontier)."""
        if doc_id in self._frontier:
            return 1.0
        max_contradiction = 0.0
        for f in self._frontier:
            try:
                for path in nx.all_simple_paths(self._graph, doc_id, f):
                    path_p = 1.0
                    for u, v in zip(path, path[1:]):
                        path_p *= self._graph.edges[u, v].get("p_nli", 0)
                    max_contradiction = max(max_contradiction, path_p)
            except nx.NetworkXNoPath:
                continue
        return 1.0 - max_contradiction

    # ---- Stats ----

    @property
    def num_nodes(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self._graph.number_of_edges()

    def stats(self) -> Dict:
        return {
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "frontier_size": len(self._frontier),
            "is_dag": nx.is_directed_acyclic_graph(self._graph),
        }

    def to_networkx(self) -> nx.DiGraph:
        return self._graph.copy()
