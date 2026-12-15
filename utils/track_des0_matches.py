"""Track dense desired-image seeds through precomputed pairwise image matches.

Requires NumPy, the caller's ImageHandling and ibvs_tools, and Matplotlib only
when show=True. Coordinates are (x, y), in the original image resolutions.
"""

from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import numpy as np


class _PatchTracks:
    """Observation graph with one candidate cell per image in each hypothesis."""

    def __init__(self, n_images, patch_size=3, beam_width=16):
        self.n_images = n_images
        self.patch_size = patch_size
        self.beam_width = beam_width
        self.graph = defaultdict(set)
        self.coords = {}
        self.coord_distance = {}
        self.solve = lru_cache(maxsize=50000)(self._solve)

    def node(self, image_id, xy):
        cell = np.floor(np.asarray(xy) / self.patch_size).astype(np.int64)
        return image_id, int(cell[0]), int(cell[1])

    def add_pair(self, image_a, image_b, xy_a, xy_b):
        for a, b in zip(xy_a, xy_b):
            na, nb = self.node(image_a, a), self.node(image_b, b)
            self.graph[na].add(nb)
            self.graph[nb].add(na)
            for node, xy in ((na, a), (nb, b)):
                center = (np.asarray(node[1:]) + 0.5) * self.patch_size
                distance = float(np.sum((xy - center) ** 2))
                if distance < self.coord_distance.get(node, np.inf):
                    # Retain a real measured endpoint, never a cell center.
                    self.coords[node] = np.asarray(xy, dtype=np.float64).copy()
                    self.coord_distance[node] = distance

    def paths(self, state):
        active = {node for node in state if node is not None}
        parents = {state[0]: None}
        queue = deque([state[0]])
        while queue:
            node = queue.popleft()
            neighbors = self.graph.get(node, set()) & active
            # The dense seed edge is local to this track. Never traverse other
            # desired pixels sharing an I0 pixel.
            if node == state[0]:
                neighbors = neighbors | {state[1]}
            elif node == state[1]:
                neighbors = neighbors | {state[0]}
            for neighbor in sorted(neighbors):
                if neighbor not in parents:
                    parents[neighbor] = node
                    queue.append(neighbor)
        paths = {}
        for node in parents:
            path = [node]
            while parents[path[-1]] is not None:
                path.append(parents[path[-1]])
            paths[node] = tuple(reversed(path))
        return paths

    def rank(self, state):
        active = {node for node in state if node is not None}
        edges = sum(len(self.graph.get(node, set()) & active) for node in active) // 2
        # Dense des0-I0 links are not in the global graph; count this seed once.
        edges += 1
        kfs = [node for node in state[2:] if node is not None]
        direct_des = sum(node in self.graph.get(state[0], ()) for node in kfs)
        direct_init = sum(node in self.graph.get(state[1], ()) for node in kfs)
        paths = self.paths(state)
        hops = sum(len(paths[node]) - 1 for node in kfs)
        return len(kfs), edges, direct_des, direct_init, -hops

    def _solve(self, des_node, init_node):
        seed = (des_node, init_node) + (None,) * (self.n_images - 2)
        beam = [seed]
        ranks = {seed: self.rank(seed)}

        def ordering(state):
            # Final tie-break affects determinism, not the evidence ranking.
            stable_key = tuple((-1, -1, -1) if n is None else n for n in state)
            return ranks[state], stable_key

        for _ in range(self.n_images - 2):
            candidates = set(beam)
            for state in beam:
                for source in state:
                    if source is None:
                        continue
                    for target in sorted(self.graph.get(source, ())):
                        image_id = target[0]
                        if state[image_id] is not None:
                            continue
                        expanded = list(state)
                        expanded[image_id] = target
                        expanded = tuple(expanded)
                        candidates.add(expanded)
                        if expanded not in ranks:
                            ranks[expanded] = self.rank(expanded)
            new_beam = sorted(candidates, key=ordering, reverse=True)[:self.beam_width]
            if new_beam == beam:
                break
            beam = new_beam

        best_rank = ranks[beam[0]]
        tied = [state for state in beam if ranks[state] == best_rank]
        selected = list(tied[0])
        ambiguous = []
        for image_id in range(2, self.n_images):
            if len({state[image_id] for state in tied}) > 1:
                selected[image_id] = None
                ambiguous.append(image_id)

        # A downstream observation cannot survive only through an ambiguous KF.
        paths = self.paths(tuple(selected))
        for image_id in range(2, self.n_images):
            if selected[image_id] not in paths:
                selected[image_id] = None
        selected = tuple(selected)
        return selected, self.rank(selected), tuple(ambiguous)


def track_des0_matches(
    test_path,
    matches_des_init,
    matches_init_des,
    ibvs_tools,
    ImageHandling,
    kf_names=None,
    patch_size=3,
    max_matches=9999,
    beam_width=16,
    keep_one_per_patch=True,
    require_all_kfs=False,
    min_kfs=1,
    max_draw_matches=100,
    show=True,
    save_pairwise=True,
    print_coordinates=False,
    output_dir=None,
):
    """Compute pairwise matches, track des0 seeds, print/save/show final matches.

    Parameters
    ----------
    matches_des_init, matches_init_des : arrays, shape (N, 2)
        Your existing DENSE des0-I0 correspondences, in (x, y) order.
        Row i in both arrays is one pair. These are not recomputed using the
        appearance matcher. Several desired pixels may share an I0 pixel.
    ibvs_tools, ImageHandling
        Your existing objects/classes, using the methods in your example.
        Images passed to this function are expected to use RGB channel order.
    patch_size : int
        Fixed nonoverlapping lookup-cell size. Set to 1 for pixel cells.
    beam_width : int
        Maximum number of competing partial tracks retained per seed-cell pair.
        This bounds runtime; the search is approximate, not exhaustive.
    keep_one_per_patch : bool
        Greedily retain the best tracks with no shared patch in ANY image,
        including des0 and I0. False preserves many-to-one candidate tracks.
    require_all_kfs : bool
        True retains only tracks containing every requested KF.
    min_kfs : int
        Otherwise, require at least this many KF observations.
    max_draw_matches : int or None
        Visualization sample size ONLY. None draws all final matches.
    show : bool
        Display the final comparison figures using Matplotlib.
    print_coordinates : bool
        Also print every final coordinate pair; default prints counts/routes.

    Returns
    -------
    dict with keys:
        tracks: list of tracks with exact seed coordinates, selected measured
            KF coordinates, image-name paths, support, and original seed index.
        matches: {kf_name: {matches_des, matches_kf, track_ids, seed_indices,
            paths}}. All coordinate arrays have shape (M, 2), including empty.
        pairwise: {(image_name_a, image_name_b): (xy_a, xy_b)} for the original
            input/computed pairs, before track-level filtering.
        stats: counts and parameter values.
        output_dir: location of saved pairwise/final PNGs.

    Notes
    -----
    Track ranking: distinct KFs, supporting original cell-to-cell links,
    direct des0 links, I0 links, then shorter paths. Duplicate match rows in
    the same pair of cells count once. Equal top-ranked hypotheses disagreeing
    on a KF leave that KF unresolved. Agreement within a patch is an
    approximation; no geometry or descriptor-based validation is added here.
    """
    for name, value in (("patch_size", patch_size), ("beam_width", beam_width)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if max_draw_matches is not None and (
        not isinstance(max_draw_matches, (int, np.integer)) or max_draw_matches < 0
    ):
        raise ValueError("max_draw_matches must be None or a nonnegative integer.")
    if kf_names is None:
        kf_names = ["keyframe2.png", "keyframe5.png", "keyframe8.png", "keyframe15.png"]
    kf_names = list(kf_names)
    names = ["des0.png", "init_img.png"] + kf_names
    if not kf_names or len(set(names)) != len(names):
        raise ValueError("Provide at least one KF; all image names must be distinct.")
    if not isinstance(min_kfs, (int, np.integer)) or not 1 <= min_kfs <= len(kf_names):
        raise ValueError("min_kfs must be between 1 and the number of KFs.")

    test_path = Path(test_path)
    output_dir = Path(output_dir) if output_dir is not None else test_path / "tracked_matches"
    output_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for name in names:
        image = ImageHandling.load_np_img(str(test_path / name))
        if image is None or np.asarray(image).ndim not in (2, 3):
            raise ValueError(f"Could not load a valid image: {test_path / name}")
        images.append(np.asarray(image))

    def clean_pair(a, b, image_a, image_b):
        arrays = []
        for value in (a, b):
            array = np.asarray(value, dtype=np.float64)
            if array.size == 0:
                array = np.empty((0, 2), dtype=np.float64)
            if array.ndim != 2 or array.shape[1] != 2:
                raise ValueError("Every coordinate list must have shape (N, 2).")
            arrays.append(array)
        a, b = arrays
        if len(a) != len(b):
            raise ValueError("The coordinate lists of a pair must have equal lengths.")
        valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        for xy, image_id in ((a, image_a), (b, image_b)):
            height, width = images[image_id].shape[:2]
            valid &= (xy[:, 0] >= 0) & (xy[:, 0] < width)
            valid &= (xy[:, 1] >= 0) & (xy[:, 1] < height)
        return a[valid], b[valid], np.flatnonzero(valid)

    seed_des, seed_init, seed_indices = clean_pair(matches_des_init, matches_init_des, 0, 1)
    print(f"Dense des0-I0 seeds: {len(seed_des)} valid, {len(matches_des_init) - len(seed_des)} rejected")
    tracker = _PatchTracks(len(names), patch_size, beam_width)
    pairwise = {(names[0], names[1]): (seed_des, seed_init)}
    pair_specs = ([(0, i) for i in range(2, len(names))]
                  + [(1, i) for i in range(2, len(names))]
                  + [(i, i + 1) for i in range(2, len(names) - 1)])

    def draw_pair(a, b, xy_a, xy_b, filename):
        chosen = np.arange(len(xy_a))
        if max_draw_matches is not None and len(chosen) > max_draw_matches:
            chosen = np.sort(np.random.default_rng(0).choice(chosen, max_draw_matches, replace=False))
        # Some custom draw_matches implementations do not support zero matches.
        if len(chosen):
            rendered = ImageHandling.draw_matches(xy_a[chosen], xy_b[chosen], images[a], images[b])
        else:
            left, right = images[a], images[b]
            if left.ndim == 2:
                left = np.repeat(left[..., None], 3, axis=2)
            if right.ndim == 2:
                right = np.repeat(right[..., None], 3, axis=2)
            left, right = left[..., :3], right[..., :3]
            rendered = np.zeros((max(len(left), len(right)), left.shape[1] + right.shape[1], 3),
                                dtype=np.result_type(left.dtype, right.dtype))
            rendered[:len(left), :left.shape[1]] = left
            rendered[:len(right), left.shape[1]:] = right
        ImageHandling.save_img(rendered, filename, str(output_dir))
        return rendered, len(chosen)

    for a, b in pair_specs:
        xy_a, xy_b, _, _ = ibvs_tools.filtered_matching(images[a], images[b], max_matches=max_matches)
        xy_a, xy_b, _ = clean_pair(xy_a, xy_b, a, b)
        pairwise[names[a], names[b]] = xy_a, xy_b
        tracker.add_pair(a, b, xy_a, xy_b)
        print(f"Pair {names[a]} <-> {names[b]}: {len(xy_a)} matches")
        if save_pairwise:
            draw_pair(a, b, xy_a, xy_b, f"raw_{Path(names[a]).stem}_to_{Path(names[b]).stem}")

    candidates = []
    unresolved_seeds = 0
    for row, (xy_des, xy_init) in enumerate(zip(seed_des, seed_init)):
        if row and row % 10000 == 0:
            print(f"Tracking: {row}/{len(seed_des)} seeds")
        des_node = tracker.node(0, xy_des)
        init_node = tracker.node(1, xy_init)
        # Most dense seeds can have no sparse continuation at either anchor.
        if not tracker.graph.get(des_node) and not tracker.graph.get(init_node):
            continue
        state, rank, ambiguous = tracker.solve(des_node, init_node)
        unresolved_seeds += bool(ambiguous)
        if rank[0] < (len(kf_names) if require_all_kfs else min_kfs):
            continue
        candidates.append((rank, int(seed_indices[row]), row, state))

    # A collision removes the weaker whole track, rather than silently joining
    # all its observations into the stronger track.
    candidates.sort(key=lambda item: (tuple(-v for v in item[0]), item[1]))
    kept = []
    occupied = set()
    for candidate in candidates:
        nodes = {node for node in candidate[3] if node is not None}
        if keep_one_per_patch and nodes & occupied:
            continue
        kept.append(candidate)
        occupied.update(nodes)
    kept.sort(key=lambda item: item[1])

    tracks = []
    for track_id, (rank, seed_index, row, state) in enumerate(kept):
        observations = {names[0]: seed_des[row].copy(), names[1]: seed_init[row].copy()}
        for image_id, node in enumerate(state[2:], 2):
            if node is not None:
                observations[names[image_id]] = tracker.coords[node].copy()
        paths = {names[node[0]]: tuple(names[p[0]] for p in path)
                 for node, path in tracker.paths(state).items()}
        tracks.append(dict(track_id=track_id, seed_index=seed_index,
                           observations=observations, paths=paths,
                           n_images=len(observations), n_edges=rank[1]))

    print(f"Candidate tracks meeting coverage requirement: {len(candidates)}")
    print(f"Seeds with unresolved top-hypothesis ties: {unresolved_seeds}")
    print(f"Tracks removed for shared patches: {len(candidates) - len(tracks)}")
    print(f"Final retained tracks: {len(tracks)}")

    matches = {}
    for image_id, name in enumerate(kf_names, 2):
        selected = [track for track in tracks if name in track["observations"]]
        xy_des = np.asarray([t["observations"][names[0]] for t in selected], dtype=np.float64).reshape(-1, 2)
        xy_kf = np.asarray([t["observations"][name] for t in selected], dtype=np.float64).reshape(-1, 2)
        paths = [t["paths"][name] for t in selected]
        direct = sum(len(path) == 2 for path in paths)
        print(f"Final des0 -> {name}: {len(selected)} matches ({direct} direct, {len(selected) - direct} indirect)")
        if print_coordinates:
            for track, a, b, path in zip(selected, xy_des, xy_kf, paths):
                print(f"  track {track['track_id']}: {tuple(a)} -> {tuple(b)}; {' -> '.join(path)}")
        matches[name] = dict(matches_des=xy_des, matches_kf=xy_kf,
                             track_ids=np.asarray([t["track_id"] for t in selected], dtype=np.int64),
                             seed_indices=np.asarray([t["seed_index"] for t in selected], dtype=np.int64),
                             paths=paths)
        rendered, drawn = draw_pair(0, image_id, xy_des, xy_kf, f"final_des0_to_{Path(name).stem}")
        if show:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(16, 7))
            ax.imshow(rendered)
            ax.set_title(f"des0 -> {name}: {len(selected)} final matches; drawing {drawn}")
            ax.axis("off")
            fig.tight_layout()

    if show:
        plt.show()
    stats = dict(valid_seeds=len(seed_des), candidate_tracks=len(candidates),
                 retained_tracks=len(tracks), unresolved_seeds=unresolved_seeds,
                 shared_patch_removals=len(candidates) - len(tracks),
                 patch_size=patch_size, beam_width=beam_width,
                 keep_one_per_patch=keep_one_per_patch,
                 require_all_kfs=require_all_kfs,
                 cache=tracker.solve.cache_info()._asdict())
    print(f"Saved comparisons in: {output_dir}")
    return dict(tracks=tracks, matches=matches, pairwise=pairwise,
                stats=stats, output_dir=str(output_dir))
