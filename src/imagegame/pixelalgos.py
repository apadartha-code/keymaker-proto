import numpy as np

def bbox(pixels):
    # Extract coordinates using generator expressions
    min_x = min(x for x, y in pixels)
    max_x = max(x for x, y in pixels)
    min_y = min(y for x, y in pixels)
    max_y = max(y for x, y in pixels)
    
    # Bounding box formats
    return (min_x, min_y, max_x, max_y)

def collect(pixel_array, threshold = 0.0):
    # Pixels are selected based on threshold value.
    dims = np.shape(pixel_array)
    # Coordinates with values of pixel_array greater than
    # threshold will be considered as valid pixels.
    vals = { (i, j): pixel_array[i][j] for i in range(dims[0]) for j in range(dims[1]) if pixel_array[i][j] > threshold }
    if len(vals) == 0:
        # No valid pixels.
        raise ValueError("No pixels found above threshold.")
    return vals

def get_frame(pixels):
    '''
    Contributed by Gemini after sufficient prodding for
    optimizations that it could not figure out itself.

    Returns: (bounding box, boundary pixels)
    - bbox: (min_x, min_y, max_x, max_y)
    - boundary: set of pixel coordinate tuples.
    '''
    if not pixels:
        return None, set()

    it = iter(pixels)
    x0, y0 = next(it)
    
    # Initialize bounds
    min_x = max_x = x0
    min_y = max_y = y0
    
    # Four distinct sets for O(1) clearing
    # We store tuples in sets to facilitate the final union
    # Note that we have already called 'next' on the iterator.
    # So, we need to save the resulting tuple and not start
    # with empty sets.
    west = {(x0, y0)}; east = {(x0, y0)}
    north = {(x0, y0)}; south = {(x0, y0)}

    for x, y in it:
        # X-axis logic (avg 1.5 comparisons)
        if x < min_x:
            min_x = x
            west = {(x, y)} # O(1) clearing and allocation
        elif x > max_x:
            max_x = x
            east = {(x, y)}
        elif x == min_x:
            west.add((x, y))
        elif x == max_x:
            east.add((x, y))

        # Y-axis logic (avg 1.5 comparisons)
        if y < min_y:
            min_y = y
            north = {(x, y)}
        elif y > max_y:
            max_y = y
            south = {(x, y)}
        elif y == min_y:
            north.add((x, y))
        elif y == max_y:
            south.add((x, y))

    bbox = (min_x, min_y, max_x, max_y)
    # Final union is O(K) where K is the number of boundary pixels
    boundary = west | east | north | south
    
    return bbox, boundary

class BorderIterator:
    def __init__(self, bbox, clockwise=True):
        x_min, y_min, x_max, y_max = bbox
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("Degenerate bounding box: {} x {}".format(x_max - x_min, y_max - y_min))
        self.bounds = ((x_min, x_max), (y_min, y_max))
        self.cw = 0 if clockwise else 1
        
        self.curr = [x_min, y_min]
        self.side = 0
        self.done = False
        
        # Pre-calculate the first side's parameters
        self._set_side_params()

    def _set_side_params(self):
        # Axis: XOR side parity with inverted direction bit
        # Axis: Clockwise starts X (0), Anticlockwise starts Y (1)
        # (self.side & 0x1) flips the axis every turn.
        # XOR with (not self.is_cw) offsets the starting axis.
        self.axis = (self.side & 0x1) ^ self.cw
        
        # Step: We use: 1 - (self.side & 0x2)
        # If side is 0 or 1: 1 - 0 = 1
        # If side is 2 or 3: 1 - 2 = -1
        self.step = 1 - (self.side & 0x2)
        
        # Target Index: bit-shift the '2' bit and invert
        # Maps side 0,1 -> index 1 (max) | side 2,3 -> index 0 (min)
        target_idx = 1 - ((self.side & 0x2) >> 1)
        self.target = self.bounds[self.axis][target_idx]

    def __iter__(self):
        return self

    def __next__(self):
        if self.done:
            raise StopIteration

        result = (self.curr[0], self.curr[1])
        
        # The Arithmetic Core
        self.curr[self.axis] += self.step
        
        # Check if we hit the milestone (the corner)
        if self.curr[self.axis] == self.target:
            self.side += 1
            if self.side < 4:
                self._set_side_params()
            else:
                self.done = True

        return result

def ensure_frame(pixel_map, frame_value):
    '''
    Returns the updated pixel_map after adding all missing
    border pixels.
    '''
    bbox, border_pixels = get_frame(pixel_map)
    it = BorderIterator(bbox) # We shall go in the default direction.
    for p in it:
        if p not in border_pixels:
            pixel_map[p] = frame_value
    return pixel_map

def add_outer_frame(pixel_map, frame_value):
    '''
    This adds a complete outer border which is one pixel
    external to the bounding box. Returns the updated
    pixel_map. Note that it does not add the corners.
    '''
    bbox, border_pixels = get_frame(pixel_map)
    x_min, y_min, x_max, y_max = bbox
    try:
        it = BorderIterator(bbox) # We shall go in the default direction.
    except ValueError as ve:
        # Degenerate bounding box. No outer frame to add.
        return pixel_map
    for x, y in it:
        if x == x_min:
            pixel_map[(x_min - 1, y)] = frame_value
        elif x == x_max:
            pixel_map[(x_max + 1, y)] = frame_value
        if y == y_min:
            pixel_map[(x, y_min - 1)] = frame_value
        elif y == y_max:
            pixel_map[(x, y_max + 1)] = frame_value
    return pixel_map

def get_8_neighbors(p, pixel_set, no_diag = False):
    x, y = p
    neighbors = []
    # First check the horizontal and vertical.
    for dx, dy in [ (-1, 0), (0, 1), (1, 0), (0, -1) ]:
        neighbor = (x + dx, y + dy)
        if neighbor in pixel_set:
            neighbors.append(neighbor)

    if no_diag is False:
        # Now check for the diagonals and add if they are not redundant.
        for dx, dy in [ (-1, -1), (-1, 1), (1, 1), (1, -1) ]:
            neighbor = (x + dx, y + dy)
            if neighbor in pixel_set:
                if (x, y + dy) not in pixel_set and (x + dx, y) not in pixel_set:
                    # We cannot walk the sides of the square to reach the same pt.
                    neighbors.append(neighbor)
    
    return neighbors

def build_adj_list(pixel_map, frame_value = None):
    '''
    If frame value is provided, it will consider all pixels with
    (sign * value) >= frame_value as outer border and prune excessive
    connections with it. Note about sign of frame value: If sign is
    -ve, the comparison is inverted:
    > Frame value: 5, pixel value 3: 1 * 3 < 5 - not a frame pixel
    > Frame value: 5, pixel value 7: 1 * 7 > 5 - frame pixel
    > Frame value: -5, pixel value 3: -1 * 3 = -3 > -5 - frame pixel
    > Frame value: -5, pixel value 7: -1 * 7 = -7 < -5 - not a frame pixel
    '''
    adj = {}
    pixel_set = set(pixel_map.keys())
    border_pixels = set()
    outer_pixels = set()
    frame_sign = -1 if frame_value is not None and frame_value < 0 else 1
    for p, val in pixel_map.items():
        i, j = p

        if frame_value is not None and  frame_sign * pixel_map[p] >= frame_value:
            outer_pixels.add(p)
        else:
            nbhd = get_8_neighbors(p, pixel_set)
            adj[p] = []
            outer_connects = 0
            for n in nbhd:
                if frame_value is None or frame_sign * pixel_map[n] < frame_value:
                    adj[p].append(n)
                else:
                    outer_connects += 1
            if outer_connects > 0:
                border_pixels.add(p) # Mark this as a border pixel.

    if len(outer_pixels) > 0:
        for p in outer_pixels:
            adj[p] = get_8_neighbors(p, outer_pixels)
        # There exists an outer border. Connect only those pixels from
        # the actual border to the outer border which have a missing
        # border pixel in it's neighborhood.
        for p in border_pixels:
            nbhd = get_8_neighbors(p, border_pixels)
            if len(nbhd) < 2:
                # This one is adjacent to a missing border pixel.
                nbhd = get_8_neighbors(p, outer_pixels, no_diag=True)
                q = nbhd[0]
                adj[p].append(q)
                adj[q].append(p)
    
    return adj

# contour_list is a sequence of pixels to be traversed.
# Each shall be a neighbor of the successor and the last
# shall be a neighbor of the first.
# Three outcomes are possible:
#   Inside, outside or on the contour.
# We shall only treat the first as True.
def pixel_in_contour(pix, contour_list):
    # Use a horizontal ray (same row).
    pix_row, pix_col = pix
    n = len(contour_list)
    # There cannot be any gaps in the contour,
    # so it's sufficient to collect all the
    # columns at the same row... Let's take
    # right side (ordered by increasing index)
    cpixels = sorted([ (idx, p[1]) for idx, p in enumerate(contour_list) if p[0] == pix_row and p[1] >= pix_col ], key=lambda x: x[0])
    if len(cpixels) == 0:
        return False # No intersection with the row.
    min_col = min([ col for idx, col in cpixels ])
    if pix_col == min_col:
        return False # On the contour.
    gaps = [ i for i in range(len(cpixels) - 1) if cpixels[i][0] + 1 != cpixels[i + 1][0] ]
    # Check if the wrap around also has gaps...
    if (cpixels[-1][0] + 1) % n != cpixels[0][0]:
        gaps.append(len(cpixels) - 1)
    '''
    # Add a dummy to force an intersection check
    # on the last valid contour pixel in the list...
    cpixels.append((n + 2, -1))
    '''
    # Even or odd intersection counts?
    intersect_counts = 0
    for i in range(len(gaps)):
        start_idx = cpixels[ (gaps[i] + 1) % len(cpixels) ][0]
        row1 = contour_list[ (start_idx - 1) % n ][0]
        end_idx = cpixels[ gaps[ (i + 1) % len(gaps) ] ][0]
        row2 = contour_list[ (end_idx + 1) % n ][0]
        if row1 != row2:
            intersect_counts += 1
    return intersect_counts % 2 == 1 # Odd intersections mean inside.

def slice_cycle(cycle, start, stop):
    '''
    stop is excluded. It can be same as start, resulting in rotation.
    '''
    if start == 0 and stop == start:
        return cycle
    
    if stop > start:
        return cycle[start:stop]
    # Wrap-around.
    return cycle[start:] + cycle[:stop]

def are_sequences_same(seq1, seq2):
    '''
    Contributed by Gemini.
    Checks if the two sequences are same in the forward
    or reverse direction. More beautiful than the most efficient
    algorithm, but may still be more eficient due to 'all' being
    coded in C.
    '''
    if seq1 is seq2: return True
    if len(seq1) != len(seq2): return False
    if not seq1: return True

    # Python's 'or' short-circuits the second 'all'
    # 'all' short-circuits as soon as it hits a False
    return all(seq1[i] == seq2[i] for i in range(len(seq1))) or \
           all(seq1[i] == seq2[-1-i] for i in range(len(seq1)))

def canonical_start_index(contour):
    '''
    Find the index of the coordinate that has the
    lowest value of x for y_min.
    '''
    # Find Canonical Start Index:
    # (Northernmost (min row), then Westernmost (min col))
    best_idx = 0
    min_x, min_y = contour[0]

    for i in range(1, len(contour)):
        x, y = contour[i]
        if x < min_x:
            min_x = x
            min_y = y
            best_idx = i
        elif x == min_x and y < min_y:
            min_y = y
            best_idx = i

    return best_idx

def shoelace(contour):
    '''
    Utility routine to compute the sum of trapezoids
    for area of the enclosure of a contour (theoretical).
    Useful in finding area or direction of the contour.

    Note: The value is returned with the sign. Apply
    abs(.) when using to calculate area.
    '''
    # Convert to a numpy array for vectorized operations
    pts = np.asarray(contour, dtype=np.float64)
    N = len(pts)
    
    if N < 3:
        return 0.0, N  # A polygon needs at least 3 points
        
    x = pts[:, 0]
    y = pts[:, 1]
    
    # 1. Shoelace Formula (Vectorized shift using np.roll)
    # x_i * y_{i+1} - x_{i+1} * y_i
    signed_shoelace_area = 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    return signed_shoelace_area, N

def is_counter_clockwise(contour):
    signed_sum_area, N = shoelace(contour)
    if signed_sum_area == 0.0:
        raise ValueError("Contour is degenerate or collinear!")
    return signed_sum_area < 0 # Counter-clockwise is negative.

'''
The following code calculates the total number of pixels,
including the border for a contour. Code and explanation
contributed by Gemini.
'''
## Explanation for formula:
# MATH DERIVATION:
# We want the total pixel count: Total = i + b
# Where 'i' is interior pixels and 'b' is boundary pixels.
#
# From Pick's Theorem: Area = i + b/2 - 1
# Solving for 'i':     i = Area - b/2 + 1
#
# Substituting 'i' back into the Total equation:
# Total = (Area - b/2 + 1) + b
# Total = Area + b/2 + 1
#
# Since the Shoelace Formula calculates the continuous geometric Area,
# Total Pixels = Shoelace_Area + (Boundary_Count / 2) + 1
def find_enclosed_area(contour):
    """
    Calculates the enclosed pixel area of a non-intersecting contour.
    
    Parameters:
    contour (array-like): An N_points x 2 array or list of (x, y) coordinates 
                          ordered sequentially around the perimeter.
                          
    Returns:
    int: The total number of enclosed pixels.
    """
    '''
    # The following has been refactored to a separate function:
    # "shoelace" (above).
    
    # Convert to a numpy array for vectorized operations
    pts = np.asarray(contour, dtype=np.float64)
    N = len(pts)
    
    if N < 3:
        return 0  # A polygon needs at least 3 points
        
    x = pts[:, 0]
    y = pts[:, 1]
    
    # 1. Shoelace Formula (Vectorized shift using np.roll)
    # x_i * y_{i+1} - x_{i+1} * y_i
    shoelace_area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    
    # 2. Number of boundary pixels
    # (If the contour contains every single pixel step, P is just N)
    P = N 
    '''
    shoelace_area, N = shoelace(contour)
    if N < 3:
        return 0 # A polygon needs at least 3 points
    
    # 3. Apply Pick's Theorem adjustment for discrete pixel grid
    # total_pixels = shoelace_area + (P / 2) + 1
    total_pixels = abs(shoelace_area) + (N / 2) + 1
    
    return int(round(total_pixels))

#####
# Run the tests directly.
if __name__ == "__main__":
    test_border_iterator = False
    test_pixel_in_contour = False
    test_contour_area = False
    
    def test_for_pixel_in_contour(contour, result_map):
        for p, outcome in result_map.items():
            result = pixel_in_contour(p, contour)
            if result is not outcome:
                print("{} result {} does not match expected {}".format(p, result, outcome))
            else:
                print("{} result {} matches expected {}".format(p, result, outcome))
        print("Testing the contour itself. These points should all result in False.")
        for p in contour:
            result = pixel_in_contour(p, contour)
            if result is True:
                print("{} result {} does not match expected False".format(p, result))
            else:
                print("{} result {} matches expected False".format(p, result))

    if test_contour_area is True:
        print("Testing contour area example...")
        # --- Example Usage ---
        # A simple 4x4 pixel square contour defined by its perimeter coordinates
        # (0,0) -> (3,0) -> (3,3) -> (0,3) (comprising 12 perimeter pixels total)
        square_contour = [
            (0,0), (1,0), (2,0), (3,0),
            (3,1), (3,2), (3,3),
            (2,3), (1,3), (0,3),
            (0,2), (0,1)
        ]
        
        area = find_enclosed_area(square_contour)
        print(f"Enclosed Area: {area} pixels") 
        # Output will correctly account for the full 4x4 grid bounding box = 16 pixels
            
    if test_border_iterator is True:
        print("Testing BorderIterator example...")
        # Assuming BorderIterator is already defined
        bbox = (0, 0, 10, 10) # x_min, y_min, x_max, y_max
        iterator = BorderIterator(bbox, clockwise=True)
        
        # 1. Identify indices that meet a specific criteria
        # Criteria: The sum of coordinates is a multiple of 5
        matches = [
            (idx, coord) 
            for idx, coord in enumerate(iterator) 
            if (coord[0] + coord[1]) % 5 == 0
        ]
        
        print(f"{'Index':<8} | {'Coordinate':<12} | {'Step Distance'}")
        print("-" * 40)
        
        # 2. Calculate distances between consecutive matches
        for i in range(len(matches)):
            idx, coord = matches[i]
            
            if i > 0:
                prev_idx = matches[i-1][0]
                dist = idx - prev_idx
                print(f"{idx:<8} | {str(coord):<12} | +{dist}")
            else:
                print(f"{idx:<8} | {str(coord):<12} | Start")
        
        # 3. Calculate total border length 
        # (Handy for "loop-around" distance calculation)
        total_steps = (bbox[2] - bbox[0]) * 2 + (bbox[3] - bbox[1]) * 2
        print(f"\nTotal Border Perimeter: {total_steps} units")  
        
    '''
    0  0  0  0  0  0  0  0
    0  0  0  0  0  0  0  0
    0  0 11  0 13  0  0  0
    0 10  0 12  0  1  2  0
    0  0  9  0  0  0  3  0
    0  0  8  0  0  0  4  0
    0  0  0  7  6  5  0  0
    0  0  0  0  0  0  0  0
    [ (3, 5), (3, 6), (4, 6), (5, 6), (6, 5), (6, 4), (6, 3), (5, 2), (4, 2), (3, 1), (2, 2), (3, 3), (2, 4) ]
    '''
    if test_pixel_in_contour is True:
        test_contour = [ (3, 5), (3, 6), (4, 6), (5, 6), (6, 5), (6, 4), (6, 3), (5, 2), (4, 2), (3, 1), (2, 2), (3, 3), (2, 4) ]
        tests = {
            (2, 3): False,
            (3, 4): True,
            (3, 2): True,
            (5, 1): False,
            (5, 4): True
        }
        # First test in forward direction.
        print("Testing contour traversal in forward direction.")
        test_for_pixel_in_contour(test_contour, tests)
        # Now after a rotation...
        print("Testing contour traversal after rotation.")
        test_contour2 = test_contour[1:] + test_contour[:1]
        test_for_pixel_in_contour(test_contour2, tests)
        # Now in reverse direction.
        print("Testing contour traversal in reverse direction.")
        test_contour.reverse()
        test_for_pixel_in_contour(test_contour, tests)