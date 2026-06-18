import sys
import os
# import time
import math
import hashlib
import numpy as np
import random
# from PIL import Image
from skimage import io, segmentation

from .labelmask import LabelMask
from .contour_encoding import contour_encodings
from .sequential_encoder import SequentialEncoder

def seed_random(seed_str):
    '''
    To remain thread-safe and maintain session isolation
    in case of web apps, we shall initialize independent
    RNGs (random number generators) and return them.
    '''
    # Hash the string and convert it to an integer
    string_hash = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    int_seed = int(string_hash, 16) % (2**32) # Fits within a 32-bit integer
    rng = random.Random(int_seed)
    return rng

class ImageGame:
    ENCODING_LENGTH = 256
    
    def __init__(self, url_or_path, parts = 256):
        if parts < 1:
            raise ValueError("Number of segmentation parts need to be positive.")
        self.url_or_path = url_or_path
        self.parts = parts
        self._ready = False
        self._mask = None
        self.width = 400  # Default fallback
        self.height = 400 # Default fallback
        self._label_map = {}
        self._se = None
        self._rng = None

    def _prepare_encodings(self):
        lm = LabelMask(self._mask)
        contours = []
        for l in lm.labels():
            contour = lm.outer_border(l)
            contours.append(contour)
            self._label_map[l] = len(contours) - 1
        bitstrings = contour_encodings(contours, self.ENCODING_LENGTH)
        self._se = SequentialEncoder(bitstrings)

    def prepare(self, actual_filepath=None):
        image = io.imread(actual_filepath)
        dims = np.shape(image)
        rows = dims[0]
        cols = dims[1]
        pixels = rows * cols
        min_size_min = 1
        min_size_max = pixels // self.parts
        mask = None
        while min_size_max - min_size_min > 1:
            min_size = (min_size_max + min_size_min) // 2
            mask = segmentation.felzenszwalb(image,
                                             scale = 2,
                                             sigma=5,
                                             min_size=min_size)
            seg_count = np.max(mask) + 1
            print("DEBUG: Segment count is {} for min_size = {}".format(seg_count, min_size))
            if seg_count == self.parts:
                break
            if seg_count > self.parts:
                # Should increase the min_size.
                min_size_min = min_size
            else:
                min_size_max = min_size
        self._mask = mask
        self._prepare_encodings()
        self._ready = True

    def ready(self):
        return self._ready

    def mask(self):
        if self._mask is None:
            raise ValueError("Mask is not prepared yet.")
        return self._mask

    def update(self, input):
        update_seq = []
        generated = False
        if isinstance(input, str):
            if self._se is None:
                raise RuntimeError("Sequential Encoder is not initialized. Call prepare(...) first.")
            if self._rng is not None:
                raise RuntimeError("Use password only once. Average password entropy is too low for repeated use.")
            self._rng = seed_random(input)
            # First decide the number of updates. Since we have A alphabets,
            # each update adds k = log(A, base=2) bits of entropy in theory.
            # Our target should be 256 bits, meaning we need ceil(256 / k) = N
            # updates. A fixed number of updates become predictable, so we 
            # shall choose a random number between 0 and N.
            max_index = self._se.count()
            entropy_bits = math.log(max_index, 2)
            max_updates = int(self.ENCODING_LENGTH / entropy_bits) + 1
            updates = self._rng.randrange(0, max_updates)
            update_seq = [ self._rng.randrange(0, max_index) for _ in range(updates) ]
            generated = True
            print("DEBUG: Max index = {}, Max updates = {}, Updates:".format(max_index, max_updates), update_seq)
        elif isinstance(input, list):
            if len(input) == 0:
                raise ValueError("Got empty list for input.")
            if isinstance(input[0], int) is False:
                raise ValueError("input as list should be of ints.")
            update_seq.extend(input)
        else:
            raise TypeError("Invalid payload type for update. Only string (once) or list of ints allowed.")

        for i in update_seq:
            self._se.update(self._label_map[i])
        return update_seq if generated else True

    def result(self):
        return self._se.get_hex()
        # return "SUCCESS_TOKEN_GAME_COMPLETED_2026_PROD"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Provide an image file path.")
        exit(0)
    imgpath = sys.argv[1]
    ig = ImageGame("")
    ig.prepare(imgpath)
    is_ready = ig.ready()
    print("Ready:", is_ready)
    if not is_ready:
        print("Error: Image preparation failed.")
        exit(-1)
    m = ig.mask()
    print("Image mask dimensions:", np.shape(m))
    ig.update("Jhumritalaia")
    ig.update([1, 2, 4])
    print("Output:", ig.result())