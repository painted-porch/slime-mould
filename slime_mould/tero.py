"""
The slime mould's rule, as Tero, Kobayashi and Nakagaki (2007) and Tero et al. (2010) wrote it.

The plasmodium is a network of tubes. Protoplasm flows through a tube from high
pressure to low, like water through a pipe (Hagen-Poiseuille flow):
``Q_ij = D_ij (p_i - p_j) / L_ij``, where ``L_ij`` is the tube's length and
``D_ij`` its conductivity, which grows with its thickness.

Each time step, one food source is chosen at random to push a fixed amount of
flow ``I0`` into the network and another to draw the same amount out. At every
other point what flows in flows out. That fixes the pressures, and so the flow
in every tube.

Then every tube adapts: ``dD/dt = f(|Q|) - D``, with
``f(Q) = Q^gamma / (1 + Q^gamma)`` (Tero et al. 2010). A tube that carries much
flow thickens; one that carries little thins away. ``gamma`` sets how sharply
heavy use is rewarded. The 2007 paper steps this semi-implicitly:
``D_new = (D + dt f(|Q|)) / (1 + dt)``, and starts every tube at a random
conductivity between 0.5 and 1.0.

The 2010 paper models Tokyo, the centre of the region, as seven food sources
instead of one; here that is a weight of 7 when the source and the sink are
drawn.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from slime_mould.networks import Network

#: Below this a tube's flow is the solver's leak to ground, not flow (used with ``connected_only``).
LEAK_FLOW = 1e-9


@dataclass(frozen=True)
class TeroParams:
    """
    Settings of the rule.

    Attributes
    ----------
    gamma : float
        How sharply flow is rewarded (the 2010 paper's ``gamma``).
    flow : float
        ``I0``, the flow each source pushes in.
    dt : float
        The time step.
    start_low, start_high : float
        The range the starting conductivities are drawn from.
    """

    gamma: float
    flow: float
    dt: float = 0.1
    start_low: float = 0.5
    start_high: float = 1.0


def adapt(conductivity: NDArray[np.float64], flux: NDArray[np.float64], params: TeroParams) -> NDArray[np.float64]:
    """Return the conductivities after one semi-implicit step of ``dD/dt = f(|Q|) - D``."""
    q = np.abs(flux) ** params.gamma
    out: NDArray[np.float64] = (conductivity + params.dt * q / (1.0 + q)) / (1.0 + params.dt)
    return out


class TeroNetwork:
    """
    A tube network evolving under the slime mould's rule.

    Parameters
    ----------
    points : array of float, shape (n, 2)
        Every node's position.
    edges : array of int, shape (m, 2)
        The tubes, as pairs of nodes.
    food : list of int
        The food-source nodes, one per city, in city order.
    weights : list of float
        Each food source's weight when a source and a sink are drawn.
    params : TeroParams
        The rule's settings.
    rng : numpy.random.Generator
        The random draws (starting conductivities, source and sink).
    """

    def __init__(self, points: NDArray[np.float64], edges: NDArray[np.int64], food: list[int],
                 weights: list[float], params: TeroParams, rng: np.random.Generator) -> None:
        self.points, self.edges, self.food, self.params, self.rng = points, edges, food, params, rng
        self.weights = np.asarray(weights, dtype=np.float64) / float(np.sum(weights))
        self.length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        self.conductivity = rng.uniform(params.start_low, params.start_high, size=len(edges))
        #: A running mean of each tube's conductivity over about ``memory`` steps, so that a tube used only
        #: when its own city is drawn is judged by its typical thickness, not by one instant.
        self.average = self.conductivity.copy()
        self.memory = 1000
        self.t = 0.0
        #: When set, :meth:`expected_all` counts only source-sink pairs that built tubes (conductivity above 0)
        #: join, so a food source not yet reached sends no flow. Off by default: the earlier tasks keep the tiny
        #: leak's flow on a cut-off city exactly as they were run.
        self.connected_only = False

    def flux(self, source: int, sink: int) -> NDArray[np.float64]:
        """
        Return the flow in every tube when ``source`` pushes ``I0`` in and ``sink`` draws it out.

        The sink's pressure is fixed at zero; nodes cut off from the sink carry no flow.
        """
        n = len(self.points)
        g = self.conductivity / self.length
        i, j = self.edges[:, 0], self.edges[:, 1]
        rows = np.concatenate([i, j, i, j])
        cols = np.concatenate([j, i, i, j])
        data = np.concatenate([-g, -g, g, g])
        lap = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        keep = np.ones(n, dtype=bool)
        keep[sink] = False
        rhs = np.zeros(n)
        rhs[source] = self.params.flow
        # A tiny leak to ground keeps the system solvable where tubes have all but vanished.
        reduced = (lap[keep][:, keep] + 1e-12 * identity(n - 1, format="csr")).tocsc()
        pressure = np.zeros(n)
        pressure[keep] = spsolve(reduced, rhs[keep])
        out: NDArray[np.float64] = g * (pressure[i] - pressure[j])
        return out

    def draw_pair(self) -> tuple[int, int]:
        """Draw a source and a sink, two different food sources, by weight."""
        a, b = self.rng.choice(len(self.food), size=2, replace=False, p=self.weights)
        return self.food[int(a)], self.food[int(b)]

    def step(self) -> None:
        """Play one time step: draw a source and a sink, find the flow, and let every tube adapt."""
        source, sink = self.draw_pair()
        self.conductivity = adapt(self.conductivity, self.flux(source, sink), self.params)
        self.average += (self.conductivity - self.average) / self.memory
        self.t += self.params.dt

    def expected_response(self) -> NDArray[np.float64]:
        """
        Return each tube's mean ``f(|Q|)`` over every source-sink pair, weighted by how often the pair is drawn.

        Over many small steps a tube settles to the mean of ``f(|Q|)``, not to ``f`` of the mean flow, since
        ``f`` is not linear; this is that mean, computed exactly.
        """
        return self.expected()[0]

    def expected(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Return each tube's mean ``f(|Q|)`` and mean ``|Q|`` over every source-sink pair, weighted by its chance.

        Returns
        -------
        tuple
            The expected response (the growth signal) and the expected flow.
        """
        response, flow, _ = self.expected_all()
        return response, flow

    def expected_all(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        Return each tube's mean ``f(|Q|)``, mean ``|Q|`` and mean ``Q**2`` over every source-sink pair.

        The mean squared flow sets the work needed to push the flow through a tube: ``Q**2 L / D`` per pair.
        With :attr:`connected_only` set, a pair that built tubes do not join is skipped.
        """
        response = np.zeros(len(self.edges))
        flow = np.zeros(len(self.edges))
        square = np.zeros(len(self.edges))
        w = self.weights
        part = self._parts() if self.connected_only else None
        for a in range(len(self.food)):
            for b in range(a + 1, len(self.food)):
                if part is not None and part[self.food[a]] != part[self.food[b]]:
                    continue
                chance = w[a] * w[b] / (1 - w[a]) + w[b] * w[a] / (1 - w[b])
                q = np.abs(self.flux(self.food[a], self.food[b]))
                if part is not None:
                    # A dead-end tube carries no flow; the solver's tiny leak to ground leaves about 1e-12 there.
                    q[q < LEAK_FLOW] = 0.0
                g = q ** self.params.gamma
                response += chance * g / (1.0 + g)
                flow += chance * q
                square += chance * q * q
        return response, flow, square

    def _parts(self) -> NDArray[np.int32]:
        """Return each node's connected part over the built tubes (conductivity above 0)."""
        built = self.conductivity > 0
        n = len(self.points)
        graph = coo_matrix((np.ones(int(built.sum())), (self.edges[built, 0], self.edges[built, 1])), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        out: NDArray[np.int32] = labels
        return out

    def round(self, dt: float) -> None:
        """
        Play one large round: every tube adapts toward its expected response with one step of size ``dt``.

        This is the coarse version an agent can afford: one decision per round instead of one per tiny step.
        """
        target = self.expected_response()
        self.conductivity = (self.conductivity + dt * target) / (1.0 + dt)
        self.average = self.conductivity.copy()
        self.t += dt

    def network(self, threshold: float, cities: int) -> Network:
        """
        Return the surviving network: tubes whose running-mean conductivity is above ``threshold``, dead ends trimmed.

        Dead ends that reach no city are removed, as the slime mould withdraws them, and chains through
        nodes where only two tubes meet become one link.

        Parameters
        ----------
        threshold : float
            The least conductivity a tube needs to count as present.
        cities : int
            How many of the food nodes are cities (the first ``cities`` entries of ``food``).
        """
        city_nodes = set(self.food[:cities])
        alive = [(int(a), int(b), float(ln)) for (a, b), ln, d in zip(self.edges, self.length, self.average,
                                                                         strict=True) if d > threshold]
        neighbours: dict[int, dict[int, float]] = defaultdict(dict)
        for a, b, ln in alive:
            neighbours[a][b] = ln
            neighbours[b][a] = ln
        loose = [v for v in neighbours if len(neighbours[v]) == 1 and v not in city_nodes]
        while loose:
            v = loose.pop()
            if v not in neighbours or len(neighbours[v]) != 1:
                continue
            (u,) = neighbours[v]
            del neighbours[u][v], neighbours[v]
            if len(neighbours[u]) == 1 and u not in city_nodes:
                loose.append(u)
        keep = {v for v in neighbours if v in city_nodes or len(neighbours[v]) != 2} | city_nodes
        links: set[tuple[int, int, float]] = set()
        for start in keep:
            for first in neighbours.get(start, {}):
                previous, here, total = start, first, neighbours[start][first]
                while here not in keep:
                    nxt = next(q for q in neighbours[here] if q != previous)
                    total += neighbours[here][nxt]
                    previous, here = here, nxt
                if start < here:
                    links.add((start, here, round(total, 9)))
        ordered = list(self.food[:cities]) + sorted(keep - city_nodes)
        index = {v: k for k, v in enumerate(ordered)}
        return Network(self.points[ordered], tuple(range(cities)),
                       tuple(sorted((index[a], index[b], ln) for a, b, ln in links)))
