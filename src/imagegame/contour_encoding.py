import numpy as np

from .pixelalgos import is_counter_clockwise, canonical_start_index

def generate_complex_contour(contour, canonical_start_index, is_cclockwise):
    '''
    Transforms a pixel contour into a standardized numpy array of complex numbers
    starting from a canonical index and traveling counter-clockwise.
    
    :param contour: List of (x, y) tuples representing the pixel sequence.
    :param canonical_start_index: Int index where the standardized contour should begin.
    :param is_cclockwise: Boolean indicating if the input contour is already CCW.
    :return: A 1D numpy array of complex128 numbers.
    '''
    if not contour:
        return np.array([], dtype=np.complex128)

    # 1. Shift the contour to start at the canonical index
    # Slicing avoids loop overhead and re-centers the array instantly
    standardized = contour[canonical_start_index:] + contour[:canonical_start_index]

    # 2. Enforce the counter-clockwise direction
    if not is_cclockwise:
        # To reverse a closed loop while keeping the first element fixed at index 0,
        # we keep the first element intact and reverse the entire remaining sequence.
        standardized = [standardized[0]] + standardized[:0:-1]

    # 3. Convert to a numpy complex array (x + 1j * y)
    # Separating X and Y components lets numpy vectorize the creation efficiently
    contour_np = np.array(standardized, dtype=np.float64)
    x_coords = contour_np[:, 0]
    y_coords = contour_np[:, 1]

    # Combine into a complex array: x + i * y
    complex_sequence = x_coords + 1j * y_coords

    return complex_sequence

def compute_fourier_descriptor_features(complex_array, N):
    '''
    Resizes a complex contour array to N, computes its FFT, and flattens the 
    resulting complex coefficients into a 1D real array of size 2N.
    
    :param complex_array: 1D numpy array of complex numbers.
    :param N: Positive integer representing the target length for the FFT.
    :return: 1D numpy array of float64 numbers with length 2N.
    '''
    current_length = len(complex_array)
    
    # 1. Resize the array to exactly length N
    if current_length > N:
        # Truncate from the right
        resized_array = complex_array[:N]
    elif current_length < N:
        # Pad with complex zeros on the right
        pad_size = N - current_length
        resized_array = np.pad(complex_array, (0, pad_size), mode='constant', constant_values=0j)
    else:
        resized_array = complex_array

    # 2. Compute the 1D Fast Fourier Transform
    fft_coefficients = np.fft.fft(resized_array)

    # 3. Flatten complex numbers into a sequence of (Real, Imag) pairs
    # np.view(np.float64) splits each complex128 into two consecutive float64 values,
    # which is incredibly fast because it's a zero-copy memory reinterpretation.
    real_features = fft_coefficients.view(np.float64)

    return real_features

def fft_encode(contour, N):
    '''
    Represents the pixel sequence as a complex sequence [ (x + i.y) ]
    and computes FFT on the adjusted length of N, padding with 0 if
    shorter. Then, the resulting complex sequence of length N is
    converted back to real sequence of length 2N.
    '''
    is_cclockwise = is_counter_clockwise(contour)
    start_index = canonical_start_index(contour)
    return compute_fourier_descriptor_features(generate_complex_contour(contour, start_index, is_cclockwise), N)

def contour_encodings(contours, encode_length):
    '''
    contours: Array of N pixel sequences.
    encode_length: Length of bit-strings. Must be positive and even.
    returns array of N bitstrings (e.g: "101010") respectively for
    each contour.
    '''
    if encode_length <= 0:
        raise ValueError("Encoding length {} needs to be positive.".format(encode_length))
    if encode_length % 2 == 1:
        raise ValueError("Encoding length {} needs to be even.".format(encode_length))

    fft_length = encode_length // 2
    ffts = []
    for pixel_sequence in contours:
        ffts.append(fft_encode(pixel_sequence, fft_length))

    medians = np.median(ffts, axis = 0)
    bitstrings = []
    for fft in ffts:
        bits = [ "1" if v > m else "0" for v, m in zip(fft, medians) ]
        bitstrings.append("".join(bits))

    return bitstrings