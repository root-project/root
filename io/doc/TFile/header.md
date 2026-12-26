\page header File header format

The file header occupies the first `fBEGIN` bytes of every ROOT file. It is never
compressed, and all integers in it are **big-endian**, whatever the host. It is
written by `TFile::WriteHeader` and parsed by `TFile::Init`.

There are two layouts, selected by `fVersion` alone:

- the **small-file layout**, when `fVersion < 1000000`;
- the **large-file layout**, when `fVersion >= 1000000`. Here `fEND`, `fSeekFree`
  and `fSeekInfo` are 8 bytes instead of 4, and every later field moves.

## Layout

Byte ranges are inclusive and count from 0; the large-file layout is in brackets.

| Byte Range         | Record Name | Type        | Description                                        | Member |
|--------------------|-------------|-------------|----------------------------------------------------|--------|
| 0...3              | "root"      | 4 chars     | Identifies a ROOT file; no terminator              | |
| 4...7              | Version     | int32       | `10000*major + 100*minor + patch`, plus 1000000 in the large-file layout | TFile::fVersion |
| 8...11             | BEGIN       | int32       | Offset of the first data record, and the length of the header | TFile::fBEGIN |
| 12...15 [12...19]  | END         | int32 [int64] | Offset of the first free byte at the end of the file | TFile::fEND |
| 16...19 [20...27]  | SeekFree    | int32 [int64] | Offset of the FreeSegments record                | TFile::fSeekFree |
| 20...23 [28...31]  | NbytesFree  | int32       | Total size of the FreeSegments record, key included | TFile::fNbytesFree |
| 24...27 [32...35]  | nfree       | int32       | Number of entries in the free-segment list (advisory) | `fFree->GetSize()` |
| 28...31 [36...39]  | NbytesName  | int32       | Bytes from `fBEGIN` to the start of the root directory's own fields | TDirectoryFile::fNbytesName |
| 32 [40]            | Units       | uint8       | 4 or 8; informational only, never read by ROOT     | TFile::fUnits |
| 33...36 [41...44]  | Compress    | int32       | Default compression setting, `100*algorithm + level` | TFile::fCompress |
| 37...40 [45...52]  | SeekInfo    | int32 [int64] | Offset of the StreamerInfo record                | TFile::fSeekInfo |
| 41...44 [53...56]  | NbytesInfo  | int32       | Total size of the StreamerInfo record, key included | TFile::fNbytesInfo |
| 45...46 [57...58]  | UUID vers   | int16       | TUUID class version, always 1                      | |
| 47...62 [59...74]  | UUID        | 16 bytes    | The file's UUID, RFC 4122 byte order               | TDirectory::fUUID |
| 63...fBEGIN-1 [75...fBEGIN-1] | | | Padding; not written, contents unspecified | |

Only `fEND`, `fSeekFree` and `fSeekInfo` widen. `fBEGIN` is 4 bytes in both
layouts, although it is a 64-bit member in memory, and the three lengths never
widen. The header stops being 4-byte aligned after the 1-byte `fUnits`.

## When the large-file layout is used

A header is written in the large-file layout, with 1000000 added to the version
and `fUnits` set to 8, when `fEND > 2000000000` (`TFile::kStartBigFile`) at the
time it is written (`TFile::WriteHeader`). The test is on **`fEND` alone**, and it
is strictly greater-than. Whether the layout sticks depends on when it was
first used:

- Once a file has a large-file header, every later header written after
  reopening it keeps that layout, even if `fEND` falls back below the threshold.
  Large-file headers in files below 2 GB exist.
- Within the session that first crossed the threshold, the test is repeated at
  each header write. If `fEND` has fallen back to 2000000000 or less (deleting
  the last records moves `fEND` back), the small layout is written again, with
  `fUnits` still 8 and the end of the large-file fields left in bytes 63...74.

A reader must select the layout from `fVersion`, not from `fUnits`, which ROOT
never reads back: a large layout with `fUnits` 4 and a small one with `fUnits` 8
both occur. Subtract 1000000 to recover the release number.

The other large-file flags in a file (in each key, each directory record and each
free-segment entry) are independent of this one: each structure carries its own
version word and must be sized from it.

## Fields

**BEGIN.** ROOT has written 100 since release 3.05/03; older releases wrote 64. A
reader must take the value from the header, and must not derive it from
`fVersion`: third-party writers have produced `fBEGIN` 64 with `fVersion` 40000.
The only check ROOT makes on it is `0 <= fBEGIN <= fEND`. For the ROOT file
media type, `fBEGIN` is fixed at 100 and bytes 96...99 are reserved and must be
zero (see the comment at the top of `TFile.cxx`).

**END.** The offset at which a writer would append, equal to the first offset of
the last free segment (see \ref freesegments). It is **not** necessarily the file
size:

- `fEND > file size` means the file is truncated. ROOT reports this and attempts
  to recover the file, unless the `TFile.Recover` resource is set to 0, in which
  case it refuses to open it.
- `fEND < file size` is not an error. Bytes past `fEND` are outside the format.
  They occur in files that were never closed, after the last record was deleted
  (\ref freesegments), and at least one cleanly closed file written by ROOT
  2.24/00 has four trailing bytes.

A reader must not require `fEND == file size`, nor take a mismatch as evidence
that the file was not closed.

**SeekFree, NbytesFree, nfree.** `fNbytesFree` is the record's `TKey::fNbytes`,
including the key, not its payload length; the same holds for `fNbytesInfo`.
`nfree` is the number of entries in the free-segment list, at least 1 in a file
written by ROOT, since the list always ends with the segment that runs past `fEND`.
ROOT writes `nfree` but never uses it when reading: the list is read by walking it
from `fSeekFree` (\ref freesegments). A reader should do the same. Third-party
writers have written `nfree` 0 with a two-entry list, and ROOT reads those files
normally.

**NbytesName.** The number of bytes, from `fBEGIN`, taken by the root directory
record's key **plus** the copy of the file's name and title that follows the key
(see \ref tfile). So the record's payload starts at `fBEGIN + fKeylen`, and the
`TDirectoryFile` fields (its class version, dates, offsets) start at
`fBEGIN + fNbytesName`. ROOT rejects a file whose copy of this value in the
directory record is outside [10, 10000].

**Units.** 4 in the small-file layout and 8 in the large one, with the
exceptions described above. Nothing in ROOT reads it.

**Compress.** The file's *default* setting for new records,
`100 * algorithm + level`:

| Algorithm | Meaning |
|-----------|---------|
| 0 | use the global default (resolved when writing) |
| 1 | ZLIB |
| 2 | LZMA |
| 3 | old ROOT algorithm |
| 4 | LZ4 |
| 5 | ZSTD |

Typical values are 0, 101, 207, 404 and 505. Levels 0...9 are meaningful, 0
meaning no compression. ROOT does not validate the value when it is set, so a
reader should tolerate out-of-range values. Before ROOT 5.30 the field held a bare
ZLIB level; those values still decode correctly (algorithm 0, which resolves to
the global default, ZLIB). The field says nothing about how existing records are
compressed: each compressed record identifies its own algorithm in its
compression block header.

**SeekInfo, NbytesInfo.** The record holding the `TList` of `TStreamerInfo`,
stored under the key name `StreamerInfo`. `fSeekInfo <= fBEGIN` means the file
has no such record.

**UUID.** The 16 bytes are `fTimeLow` (4), `fTimeMid` (2), `fTimeHiAndVersion`
(2), `fClockSeqHiAndReserved` (1), `fClockSeqLow` (1) and `fNode` (6), and can be
read directly as a standard UUID. ROOT never reads them: the file's UUID is taken
from the root directory record instead. The two copies are written from
the same value, but nothing checks that they agree. With the `reproducible` file
option the 16 bytes are zero (the version word stays 1), so a reader must not
require a well-formed UUID.

**Padding.** Only the first 63 (small) or 75 (large) bytes are ever written; the
rest of the header is never touched. In a new file the padding reads back as zero, but a
file opened for update keeps whatever was there before, and a header that went
back to the small layout within one session keeps stale bytes of the large-file
fields (see above). Treat the padding as "don't care".

## Locating the other top-level records

The header does not hold the offset of the root directory's KeysList; that is
`fSeekKeys` in the root directory record at `fBEGIN` (\ref tfile). The KeysList
and FreeSegments records cannot be identified from their keys: like the root
directory record, both have class name `TFile` and the file's name and title. A
reader must identify them by their offsets, `fSeekKeys` and `fSeekFree`.

## Closed and unclosed files

Closing a file writes the free-segment list and then the header, and so does
saving it with `TFile::Write`, which `TTree::AutoSave` calls. Consequently:

- `fSeekFree == 0` proves that neither `TFile::Close` nor `TFile::Write` ever
  completed on the file, although objects may have been written to it (the
  header is whatever the last header write left).
- A non-zero `fSeekFree` does **not** prove a clean close: a job that crashed
  after an autosave leaves a plausible header behind.

No header field distinguishes a cleanly closed file. When a file is opened for
writing, ROOT reads the free list only if `fSeekFree > fBEGIN`. Whether it
attempts recovery depends on `fSeekKeys` (in the root directory record) and on
`fEND` compared with the file size, not on `fSeekFree`. A reader that only reads
objects never needs the free list.

## Reading the header

1. Read the first 75 bytes (enough for either layout; `fBEGIN` may be as small as
   64, so bytes past `fBEGIN` are not header). Reject the file unless bytes 0...3
   are `root`.
2. Read `fVersion`. If it is `>= 1000000`, use the bracketed offsets and subtract
   1000000 to get the release.
3. Read `fBEGIN`; do not assume 100.
4. Read the remaining fields at the offsets for that layout.
5. Reject the file if `fBEGIN < 0` or `fBEGIN > fEND`.
6. The root directory record's key starts at `fBEGIN`; its `TDirectoryFile`
   fields start at `fBEGIN + fNbytesName` (\ref tfile).

## Historical layouts

The field order, widths and byte order have not changed since release 3.05/03.

| ROOT release       | Header |
|--------------------|--------|
| up to 3.03/06      | `fBEGIN` = 64. No UUID: bytes 45...63 are not written. |
| 3.03/07 to 3.05/02 | `fBEGIN` = 64, UUID present at bytes 45...62. |
| 3.05/03 and later  | `fBEGIN` = 100. The large-file layout exists. |
| 5.30 and later     | `fCompress` carries an algorithm as well as a level. |
| 6.20 and later     | The `reproducible` option can zero the UUID. |

This table describes what ROOT wrote; it is not a way to compute `fBEGIN`.

A file whose `fBEGIN` is smaller than the header its own layout needs (63 bytes
small, 75 large) cannot safely be updated past 2 GB: the header is rewritten in
place at every close and would overwrite the first record. A 64-byte `fBEGIN`
leaves room for the small header only.
