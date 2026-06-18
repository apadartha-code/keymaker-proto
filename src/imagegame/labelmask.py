import sys
import heapq
import numpy as np

####
# Utilities ...

def get_4_nbhd(pixel):
    return { (pixel[0] + dx, pixel[1] + dy) for dx, dy in [ (0, -1), (0, 1), (-1, 0), (1, 0) ] }

def get_4_nbhd_diag(pixel):
    return { (pixel[0] + dx, pixel[1] + dy) for dx, dy in [ (-1, -1), (-1, 1), (1, -1), (1, 1) ] }

def get_8_nbhd(pixel):
    return get_4_nbhd(pixel) | get_4_nbhd_diag(pixel)

def envelope(border_pixel_set, seed):
    # Step 1: Get all envelope pixels
    tmp_candidate_pixels = set()
    for p in border_pixel_set:
        tmp_candidate_pixels.update(get_8_nbhd(p))
    candidate_pixels = tmp_candidate_pixels - border_pixel_set

    # Step 2: Collect outer envelope pixels
    visited = set()
    remaining = [ seed ]
    while remaining:
        next = remaining.pop()
        visited.add(next)
        nbhd = get_4_nbhd(next) & candidate_pixels
        remaining += nbhd - visited
    
    return visited

class LabelMask:
    def __init__(self, mask):
        self._mask = mask
        self._dims = np.shape(mask)
        self._border_cache = None

    def build_cache(self):
        # Create the border cache and then return the data.
        rows, cols = self._dims
        max_label = np.max(self._mask) + 1
        border_collection = {}
        for x in range(rows):
            for y in range(cols):
                label = self._mask[x, y]
                if label not in border_collection:
                    border_collection[label] = { 'border': set(), 'north': None }
                # Check the 4-neighborhood for non-label pixels
                north = self._mask[x - 1, y] if x > 0 else max_label
                west = self._mask[x, y - 1] if y > 0 else max_label
                south = self._mask[x + 1, y] if x + 1 < rows else max_label
                east = self._mask[x, y + 1] if y + 1 < cols else max_label
                if label != north or label != south or label != east or label != west:
                    # This is a border pixel.
                    p = (x, y)
                    border_collection[label]['border'].add(p)
                    if border_collection[label]['north'] is None:
                        border_collection[label]['north'] = p
                    elif x < border_collection[label]['north'][0]:
                        border_collection[label]['north'] = p
        self._border_cache = border_collection

    def labels(self):
        if self._border_cache is None:
            self.build_cache()
        return [ l for l in self._border_cache ]

    def _border_pixels(self, label):
        if self._border_cache is None:
            self.build_cache()
        return self._border_cache[label]['border']

    def border_info(self, label):
        border_pixels = self._border_pixels(label)
        north = self._border_cache[label]['north']
        return border_pixels, north

    def outer_border(self, label):
        '''
        To go from the border pixels to the outer border as a contour
        of non-repeating sequence of pixels, we need to proceed in
        steps:
        Step 1: Get all envelope pixels in the 8-neighborhood of
                the border pixels. This includes inner border pixels.
        Step 2: Starting with the 'north', find the subset of
                4-connected pixels which form the outer envelope.
        Step 3: Build edges between the pixels of the outer envelope
                if and only if their set of adjacent border pixels
                overlap (intersection is not empty). This ensures that
                the sequence shall creep along the boundary perimeter.
        Step 4: Use a stack based greedy spanning tree (DFS, not BFS)
                algorithm, starting from the seed to find all paths.
                One of these paths shall creep along the outer border
                crossing over narrow single-pixel gaps and reach back
                to the seed.
        '''

        border_pixel_set, north = self.border_info(label)
        seed = (north[0] - 1, north[1])
        candidate_pixels = envelope(border_pixel_set, seed)
    
        # Step 3: Build adjacency list: Three conditions:
        # a. Do not reach across a diagonal with border pixels being the cross diag.
        # b. Connect only to other pixels which share some common border pixel
        # c. Do not reach across a dual width channel and connect diagonally to a
        #    border pixel on the other side of the channel.
        adj_list = {}
        adj_border_pixels = {}
        single_degree_pixels = []
        for p in candidate_pixels:
            nbhd4 = get_4_nbhd(p)
            bpixels4 = nbhd4 & border_pixel_set
            # For each 4-nbhd border pixel found, add it's connected diagonals if any.
            nbhd = nbhd4 | get_4_nbhd_diag(p)
            bpixels = set()
            for bpixel in bpixels4:
                nbhd1 = get_8_nbhd(bpixel) & border_pixel_set
                bpixels.update(nbhd1 & nbhd)
            bpixels.update(bpixels4)
            if bpixels:
                adj_border_pixels[p] = bpixels
                adj_list[p] = nbhd & candidate_pixels
        for p in adj_list:
            nbhd4 = get_4_nbhd(p)
            bpixels = adj_border_pixels[p]
            pruned_adjacencies = set()
            for q in adj_list[p]:
                if q in adj_border_pixels:
                    bpixels2 = adj_border_pixels[q]
                    common_border = bpixels & bpixels2
                    if common_border:
                        # is_4_nbhd = "Deprecated"
                        if q not in nbhd4:
                            # Check that this is not a diagonal crossing through border
                            # pixels. Using p as the center for reference:
                            dx = q[0] - p[0]
                            dy = q[1] - p[1]
                            b1 = (dx + p[0], p[1])
                            b2 = (p[0], dy + p[1])
                            if b1 in common_border and b2 in common_border:
                                continue
                        pruned_adjacencies.add(q)
            assert len(pruned_adjacencies) > 0, "Pixel cannot be disconnected."
            adj_list[p] = pruned_adjacencies
            if len(pruned_adjacencies) == 1:
                single_degree_pixels.append(p)
    
        # Step 4: Build a DFS spanning tree.
        stree = {} # { 'parent', '# children', 'path length' }
        edge_stack = []
        stree[seed] = { 'parent': None, 'children': 0, 'pathlen': 1 }
        for p in adj_list[seed]:
            edge_stack.append((seed, p))
        while len(stree) < len(adj_list):
            source, dest = edge_stack.pop()
            if dest not in stree:
                pathlen = stree[source]['pathlen'] + 1
                stree[dest] = { 'parent': source, 'children': 0, 'pathlen': pathlen }
                stree[source]['children'] += 1
                for p in adj_list[dest]:
                    if p not in stree:
                        edge_stack.append((dest, p))
    
        endpts = [ p for p in stree if stree[p]['children'] == 0 and p in adj_list[seed] ]
        assert len(endpts) == 1, "The seed should have a single neighbor ending the cycle."
        node = endpts[0]
        sequence = []
        while node:
            sequence.append(node)
            node = stree[node]['parent']
        sequence.reverse()
        return sequence