import array
import random
import unittest

import ROOT


# Helper function to assert that the elements of an array object and a std::vector proxy are equal
def assertVec(vec, arr):
    # cppyy automatically casts random integers to unicode characters,
    # so do the same in python so the validation doesn't fail
    if isinstance(arr, array.array) and arr.typecode in ("b", "B"):
        arr = [chr(b) for b in arr]

    tc = unittest.TestCase()
    # first check lengths match
    tc.assertEqual(len(vec), len(arr), f"Length mismatch: std::vector is {len(vec)}, array is {len(arr)}")

    tc.assertSequenceEqual(vec, arr, msg="std::vector and array differ, iadd failed")


class STL_vector(unittest.TestCase):
    """
    Tests for the pythonizations of std::vector.
    """

    def test_vec_char_data(self):
        """
        Test that calling std::vector<char>::data() returns a Python string
        that contains the characters of the vector and no exception is raised.
        Check also that the iteration over the vector runs normally (#9632).
        """

        elems = ['a', 'b', 'c']
        v = ROOT.std.vector['char'](elems)
        self.assertEqual(v.data(), ''.join(elems))

        for elem in v:
            self.assertEqual(elem, elems.pop(0))

    def test_vec_const_char_p(self):
        """
        Test that creating a std::vector<const char*> does not raise any
        exception (#11581).
        """
        ROOT.std.vector['const char*']()

    def test_stl_vector_boolean(self):
        """
        Test that the boolean conversion of a std::vector works as expected.
        https://github.com/root-project/root/issues/14573
        """
        for entry_type in ['int', 'float', 'double']:
            vector = ROOT.std.vector[entry_type]()
            self.assertTrue(vector.empty())
            self.assertFalse(bool(vector))

            vector.push_back(1)
            self.assertFalse(vector.empty())
            self.assertTrue(bool(vector))

    def test_stl_vector_iadd(self):
        import array
        import random

        """
        Test that the __iadd__ pythonization of std::vector works as expected.
        This call dispatches to std::insert
        https://github.com/root-project/root/issues/18768
        """

        # we go over all possible numeric PODs
        # https://docs.python.org/3/library/array.html
        entry_type = [
            "char",
            "unsigned char",
            "short",
            "unsigned short",
            "int",
            "unsigned int",
            "long",
            "unsigned long",
            "long long",
            "float",
            "double",
        ]
        array_type = ["b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "f", "d"]

        typemap = zip(entry_type, array_type)
        n = 5
        for dtype in typemap:
            vec = ROOT.std.vector[dtype[0]]()
            self.assertTrue(vec.empty())
            li = [random.randint(1, 100) for _ in range(n)]
            arr = array.array(dtype[1], li)
            vec += arr
            self.assertFalse(vec.empty())
            assertVec(vec, arr)
            vec.pop_back()
            arr = arr[:-1]
            assertVec(vec, arr)

    def test_stl_vector_iadd_2D(self):
        """
        Test that the __iadd__ pythonization of std::vector works as expected in 2D
        """
        initial = [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ]

        vec2d = ROOT.std.vector[ROOT.std.vector[int]](initial)
        self.assertEqual(
            len(vec2d), len(initial), f"Initial 2D vector row count wrong ({len(vec2d)} vs {len(initial)})"
        )

        # verify rows before iadd
        for idx, (subvec, sublist) in enumerate(zip(vec2d, initial)):
            with self.subTest(row=idx, phase="before"):
                assertVec(subvec, sublist)

        vec2d += initial
        expected = initial + initial

        self.assertEqual(
            len(vec2d), len(expected), f"2D vector row count after iadd wrong ({len(vec2d)} vs {len(expected)})"
        )

        for idx, (subvec, sublist) in enumerate(zip(vec2d, expected)):
            with self.subTest(row=idx, phase="after"):
                assertVec(subvec, sublist)

    def test_tree_with_containers(self):
        """
        Test that the boolean conversion of a std::vector works as expected inside a TTree.
        Also checks that the contents are correctly filled and read back.
        https://github.com/root-project/root/issues/14573
        """

        # Create a TTree
        tree = ROOT.TTree("tree", "Tree with std::vector")

        # list of random arrays with lengths between 0 and 5 (0 is always included)
        entries_to_fill = [array.array("f", [random.uniform(10, 20) for _ in range(n % 5)]) for n in range(100)]

        # Create variables to store std::vector elements
        entry_root = ROOT.std.vector(float)()

        # Create branches in the TTree
        tree.Branch("vector", entry_root)

        # Fill the TTree with 100 entries
        for entry in entries_to_fill:
            entry_root.clear()

            for element in entry:
                entry_root.push_back(element)

            tree.Fill()

        for i in range(tree.GetEntries()):
            tree.GetEntry(i)
            entry_array = entries_to_fill[i]

            self.assertEqual(len(entry_array), len(entry_root))

            self.assertEqual(bool(list(entry_root)), bool(entry_root))  # numpy arrays cannot be converted to bool

            for entry_array_i, entry_root_i in zip(entry_array, entry_root):
                self.assertEqual(entry_array_i, entry_root_i)

    def test_vector_polymorphic_after_clear(self):
        """
        Test iterating over a std::vector of polymorphic class objects after clear()
        and in a TTree branch when an empty entry follows a non-empty one (#24865).
        """
        v = ROOT.std.vector("TVector3")()
        self.assertEqual([p.X() for p in v], [])
        self.assertFalse(v.data())

        v.push_back(ROOT.TVector3(1.0, 0.0, 0.0))
        self.assertEqual([p.X() for p in v], [1.0])

        v.clear()
        self.assertEqual(len(v), 0)
        self.assertEqual([p.X() for p in v], [])
        self.assertFalse(v.data())

        tree = ROOT.TTree("tree_poly", "Tree with std::vector<TVector3>")
        branch_vec = ROOT.std.vector("TVector3")()
        tree.Branch("v", branch_vec)

        counts = (1, 0, 2)
        for n in counts:
            branch_vec.clear()
            for i in range(n):
                branch_vec.push_back(ROOT.TVector3(float(i), 0.0, 0.0))
            tree.Fill()

        for entry, n in enumerate(counts):
            tree.GetEntry(entry)
            self.assertEqual([p.X() for p in tree.v], [float(i) for i in range(n)])


class STL_set(unittest.TestCase):
    """
    Tests for the pythonizations of std::set.
    """

    def test_set_char_data(self):
        """
        Test that a std::set of char behaves as a Python set.
        """

        elems = ['a', 'b', 'b', 'c']
        s = ROOT.std.set['char'](elems)
        self.assertEqual(set(s), set(elems))
        self.assertTrue(s)

        for entry in s:
            self.assertTrue(entry in set(elems))

    def test_set_types(self):
        """
        Instantiate std::set with different types.
        """

        for entry_type in ['int', 'float', 'double', 'char', 'const char*', 'std::string']:
            ROOT.std.set[entry_type]()

    def test_stl_set_boolean(self):
        """
        Test that the boolean conversion of a std::set works as expected.
        https://github.com/root-project/root/issues/14573
        """

        for entry_type in ['int', 'float', 'double']:
            s = ROOT.std.set[entry_type]()
            self.assertTrue(s.empty())
            self.assertFalse(bool(s))

            s.insert(1)
            self.assertFalse(s.empty())
            self.assertTrue(bool(s))

    def test_stl_set_tree(self):
        """
        Test that a TTree with a std::set branch behaves as expected.
        """

        tree = ROOT.TTree("tree", "Tree with std::vector")

        entries_to_fill = [
            set(),
            {1},
            {1, 2},
        ]

        # Create variables to store std::vector elements
        entry_root = ROOT.std.set(int)()

        # Create branches in the TTree
        tree.Branch("set", entry_root)

        for entry in entries_to_fill:
            entry_root.clear()
            for element in entry:
                entry_root.insert(element)
            tree.Fill()

        for i in range(tree.GetEntries()):
            tree.GetEntry(i)
            entry_python = entries_to_fill[i]
            self.assertEqual(entry_python, set(entry_root))
            self.assertEqual(bool(entry_python), bool(entry_root))
            self.assertEqual(len(entry_python), len(entry_root))


if __name__ == '__main__':
    unittest.main()
