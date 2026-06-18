import base64

class SequentialEncoder:
    def __init__(self, bitstrings, shifts = 8):
        # Check that all the bitstrings are of equal length.
        self._encoding_lengths = len(bitstrings[0])
        for idx in range(1, len(bitstrings)):
            if len(bitstrings[idx]) != self._encoding_lengths:
                raise ValueError("Bit string [{}] (length {}) is not of length {} expected.".format(idx, len(bitstrings[idx]), self._encoding_lengths))

        if shifts <= 0:
            raise ValueError("Negative shift ({}) is not handled.".format(shifts))
        if shifts >= self._encoding_lengths:
            raise ValueError("Shift size ({}) should be less than the string length ({}).".format(shifts, self._encoding_lengths))
        self._shifts = shifts
        
        self._bitstrings = bitstrings
        self._current_encoding = None
        self._updates = 0

    # You can override this in derived classes for a SHA-256
    # collector.
    def _update(self, bitstr):
        if self._current_encoding is None:
            self._current_encoding = bitstr
        else:
            # First rotate the current encoding anti-clockwise.
            rotated_encoding = self._current_encoding[ self._shifts : ] + self._current_encoding[ : self._shifts ]
            # Convert both the strings to ints.
            num1 = int(rotated_encoding, 2)
            num2 = int(bitstr, 2)
            # perform XOR
            result = num1 ^ num2
            # Dynamically pad the output to the correct length
            # The nested '{max_len}' injects the integer 10 into the format specifier ':010b'
            self._current_encoding = f"{result:0{self._encoding_lengths}b}"
        self._updates += 1

    def count(self):
        return len(self._bitstrings)

    def bitlength(self):
        return len(self._bitstrings[0])

    def update(self, idx):
        if idx >= len(self._bitstrings):
            raise IndexError("Index {} exceeds available {} encodings.".format(idx, len(self._bitstrings)))
        self._update(self._bitstrings[idx])
        # print("DEBUG: SequentialEncoder: Update [{}]: Input: {}:".format(self._updates - 1, idx), self.get_hex())

    def get_bitstring(self):
        if self._updates == 0:
            raise RuntimeError("No update has been performed.")
        return self._current_encoding

    def get_int(self):
        if self._updates == 0:
            raise RuntimeError("No update has been performed.")
        return int(self._current_encoding, 2)

    def get_hex(self):
        num_hex = (self._encoding_lengths + 3) // 4
        as_int = self.get_int()
        hex_string = f"{as_int:0{num_hex}x}"
        return hex_string

    def get_bytes(self):
        num_bytes = (self._encoding_lengths + 7) // 8
        as_int = self.get_int()
        as_bytes = as_int.to_bytes(num_bytes, byteorder='big')
        return as_bytes

    def get_base64(self):
        as_bytes = self.get_bytes()
        # Encode bytes to a base64 string
        base64_encoded = base64.b64encode(as_bytes).decode('utf-8')
        return base64_encoded


def test_basic_encoder(samples):
    se = SequentialEncoder(samples, shifts=4)
    throws_exception = False
    try:
        se.get_bytes()
    except RuntimeError as re:
        throws_exception = True
        # print(re)
    assert throws_exception is True, "Should throw exception when get_bytes is called without any update."
    se.update(2)
    result = se.get_bitstring()
    assert result == samples[2], "First update should match the original bitstring for the index."
    # print("Bitstring:", se.get_bitstring())
    hexstr = se.get_hex()
    assert hexstr == "9cb6", "Hex representation of result should be correct."
    # print("Hex:", se.get_hex())
    base64str = se.get_base64()
    assert base64str == "nLY=", "Base 64 representation of result should be correct."
    # print("Base64:", se.get_base64())
    se.update(2)
    result = se.get_bitstring()
    # 1001-1100-1011-0110
    # Shift 4:
    # 1100-1011-0110-1001
    # XOR with:
    # 1001-1100-1011-0110
    # Result:
    # 0101-0111-1101-1111
    assert result == "0101011111011111", "Update with same index should produce correct result."
    # print("Bitstring:", se.get_bitstring())
    hexstr = se.get_hex()
    assert hexstr == "57df", "Hex representation of result should be correct."
    # print("Bytes:", se.get_bytes())
    # print("Hex:", se.get_hex())
    try:
        se.update(5)
    except IndexError as ie:
        throws_exception = True
    assert throws_exception is True, "Should throw exception when update index is outside range."
    se.update(4)
    # 0101-0111-1101-1111
    # Shift 4:
    # 0111-1101-1111-0101
    # XOR with:
    # 1100-0000-1001-1010
    # Result:
    # 1011-1101-0110-1111
    result = se.get_bitstring()
    assert result == "1011110101101111", "Update with different index should produce correct result."
    print("Passed!")

def test_long_encodings():
    samples = [
        '111101011101110110010001101010010110100111011001100001101100010001011101001011011000100111010101',
        '000100011010010110110000110110001100001010110101001101000101001111111001111000001000101001001001',
        '101001010101011111011001001000011110000110111111100001010010000010011000100001000100100110001011'
    ]

    se = SequentialEncoder(samples)
    se.update(0)
    assert len(se.get_bitstring()) == 96, "Result bitstring size should match 96 expected."
    assert len(se.get_hex()) == 24, "Result hex size should match 24 expected."
    se.update(2)
    throws_exception = False
    try:
        int_val = se.get_int()
    except:
        throws_exception = True
    assert throws_exception is False, "get_int should not throw exceptions."
    print("Passed!")

'''
import random

def generate_bitstrings(n: int, l: int) -> list[str]:
    """Generates a list of n random bitstrings, each of length l."""
    return [''.join(random.choices(['0', '1'], k=l)) for _ in range(n)]

# Example Usage: Generate 5 random bitstrings, each 16 bits long
samples = generate_bitstrings(5, 16)
print(samples)
# Output: ['1011001110100101', '0100110111000010', ...]
'''

if __name__ == "__main__":
    samples = ['0100011100001101', '0100000111001110', '1001110010110110', '1111000110101010', '1100000010011010']
    
    test_SequentialEncoder = True
    if test_SequentialEncoder:
        test_basic_encoder(samples)
        test_long_encodings()