\page freesegments Format of FreeSegments record

The FreeSegments record lists the byte ranges of the file that hold no live
record. It is never compressed, and all integers in it are **big-endian**. It is
written by `TFile::WriteFree` and read by `TFile::ReadFree`; each entry is a
`TFree`.

Reading the list is optional for a reader that only reads objects. A reader that
walks the records of a file one after another must still recognise free space,
which is marked in place (see \ref gap).

## Locating the record

The record is found only through the file header: `fSeekFree` is its offset and
`fNbytesFree` its total size, key included (see \ref header). Its key cannot
identify it, because it has class name `TFile` and the file's own name and title,
just like the root directory record and the top KeysList record.

The key has the usual layout (see \ref datarecord). Like any key, it uses 8-byte
`SeekKey` and `SeekPdir` when its own `TKey::fVersion > 1000`. That depends on
`fEND` at the time the key was built, not on where the key is, so in a file past
2 GB even a FreeSegments record near the start of the file can have a wide key.

## Entries

The payload is a sequence of entries, back to back:

| Byte Range        | Name    | Type          | Description                       | Member |
|-------------------|---------|---------------|-----------------------------------|--------|
| 0...1             | Version | int16         | 1, or 1001 for the large form     | TFree::Class_Version() |
| 2...5 [2...9]     | fFirst  | int32 [int64] | First byte of the free segment    | TFree::fFirst |
| 6...9 [10...17]   | fLast   | int32 [int64] | Last byte of the free segment     | TFree::fLast |

An entry is 10 bytes, or 18 bytes in the large form (in brackets).

**Both bounds are inclusive**: a segment's length is `fLast - fFirst + 1`, and a
one-byte segment has `fFirst == fLast`.

**The large form is chosen per entry.** An entry has version 1001 and 8-byte
bounds when its own `fLast > 2000000000` (`TFile::kStartBigFile`). Only `fLast` is
tested, strictly greater-than. Small
and large entries can therefore be interleaved in one record, and a reader must
size each entry from its own version word.

Entries are in ascending order and never overlap or touch: adjacent free
segments are merged. No interior segment is shorter than 4 bytes, because ROOT
reuses a segment only on an exact fit or with more than 3 bytes to spare, so every
interior segment can hold the 4-byte marker of \ref gap.

## The last entry

The last entry is the unallocated tail of the file. It starts at the end of the
file, and `fEND` is taken from it: `fEND == (last entry).fFirst`.

A new file starts with this entry alone, from `fBEGIN` to 2000000000 inclusive;
appending a record advances its `fFirst`. Its `fLast` is always greater than
`fEND`.

`fLast` does **not** jump to 4000000000 when the file passes 2 GB. Each time a
record no longer fits, it grows by 1000000000: 2000000000, then 3000000000, then
4000000000, and so on. A 2.5 GB file has 3000000000 and a 5.25 GB file
has 6000000000. Once `fLast` passes 2000000000, this entry switches to the 18-byte
form, and it is usually the first one to do so.

Recovering a file (`TFile::Recover`) rebuilds the list differently: past 2 GB it sets the last
entry's `fLast` to `fEND + 1000000000`, which the next write persists, and it
appends entries without merging them. A list that breaks the ordering or
multiple-of-1000000000 rules above may come from a recovered file; nothing on
disk records that a file was recovered.

## End of the list

The list is terminated by the last entry, not by a count or a length: it ends
with the first entry whose `fLast > fEND`, and ROOT stops reading there.

The two other apparent bounds are not reliable on their own:

- `nfree` in the header equals the number of entries in every ROOT-written file,
  but ROOT never reads it back, and third-party writers have written 0. Use it
  only as a cross-check.
- The payload can be longer than its entries. The payload is sized before the
  record is allocated; when the allocation consumes one of the free segments
  counted, one entry fewer is written and the rest of the payload is
  zero-filled. A parser driven by the payload length can then read a
  spurious all-zero entry.

ROOT does not check entries against the payload length. A robust reader also
stops when the payload has no room for another entry.

## Reading the list

1. If `fSeekFree <= fBEGIN` there is no list to read (ROOT makes the same
   test). A value of 0 means the list was never written; a non-zero value
   does not prove the file was closed cleanly (see \ref header).
2. Read the record at `fSeekFree`, `fNbytesFree` bytes long, and skip its key
   (`fKeylen` bytes, which vary with the file's name, title and key width).
3. Read entries: a version word, then two bounds of 4 bytes, or of 8 bytes if the
   version is greater than 1000.
4. Stop after the first entry with `fLast > fEND`, or when the payload has no room
   for another entry.

## Deleting the last record

When a freed span ends at `fEND - 1`, `fEND` moves back to the start of the span
instead of an interior segment being recorded. The file is not
truncated on disk, so `fEND` can be smaller than the file size and the bytes after
it are stale. A reader must bound a walk over the records by `fEND`, not by the
file size.
