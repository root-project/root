\page gap Free segment in middle of file

A gap is a free segment between `fBEGIN` and `fEND`, left where a record was
deleted or rewritten. Besides being listed in the FreeSegments record
(\ref freesegments), each gap is marked in place:

| Byte Range | Name   | Type  | Description |
|------------|--------|-------|-------------|
| 0...3      | Nbytes | int32 | **Negative** length of the gap, big-endian |
| 4...       |        |       | Stale bytes, not cleared |

The marker sits where a live record's `TKey::fNbytes` would be. A live record
always has `fNbytes > 0`, so the sign alone tells the two apart. A reader walking
the records from `fBEGIN` to `fEND` advances by the magnitude of a negative value
and must not interpret the bytes that follow, which usually still hold most of the
deleted record, often including a recognisable key. A value of 0 means the file
is corrupt.

## What the marker measures

The marker is written after the freed range is merged with any adjacent free
space (`TFile::MakeFree`), so:

- the magnitude is the length of the **merged** segment, not of the deleted
  record, and one marker can cover several former records;
- the marker is at the merged segment's first byte, which can come before the
  deleted record's own start;
- the magnitude is clamped to 2000000000. For a longer gap it understates the
  length, and only the FreeSegments record is correct.

Markers are also written when a new record is placed in a gap larger than it
needs: the remainder gets its own marker at the end of the new record
(`fSeekKey + fNbytes`), written together with the record (`TKey::Create`).

Directory records never become gaps: ROOT refuses to delete a key that holds a
directory.

## When the marker is missing

The four-byte write is not checked, since a lost marker only matters for
recovery. ROOT's own writers write it, with one historical exception: before ROOT
6.36, RNTuple wrote its `RBlob` keys by a separate path, so when a blob was placed
in a larger free slot, the remainder got no marker (fixed in 6.36.00). The remainder is still in the
free-segment list.

A reader that finds a key where the FreeSegments record says a gap starts should
therefore trust the list: at the start of a listed gap, skip to its `fLast + 1`
whatever the four bytes hold. A reader that follows markers alone loses its place
at the first unmarked gap.
