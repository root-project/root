// Author: Enric Tejedor CERN  10/2017

/*************************************************************************
 * Copyright (C) 1995-2022, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// clang-format off
/** \class ROOT::RDF::RCsvDS
    \ingroup dataframe
    \brief RDataFrame data source class for reading CSV files.

The RCsvDS class implements a CSV file reader for RDataFrame.

A RDataFrame that reads from a CSV file can be constructed using the factory method
ROOT::RDF::FromCSV, which accepts five parameters:
1. Path to the CSV file.
2. Boolean that specifies whether the first row of the CSV file contains headers or
not (optional, default `true`). If `false`, header names will be automatically generated as Col0, Col1, ..., ColN.
3. Delimiter (optional, default ',').
4. Chunk size (optional, default is -1 to read all) - number of lines to read at a time
5. Column Types (optional, default is an empty map). A map with column names as keys and their type
(expressed as a single character, see below) as values.

The type of columns that do not appear in the map is inferred from the data.
The supported types are:
- Integer: stored as a 64-bit long long int; can be specified in the column types map with 'L'.
- Floating point number: stored with double precision; specified with 'D'.
- Boolean: matches the literals `true` and `false`; specified with 'O'.
- String: stored as an std::string, matches anything that does not fall into any of the
previous types; specified with 'T'.

These are some formatting rules expected by the RCsvDS implementation:
- All records must have the same number of fields, in the same order.
- Any field may be quoted.
~~~
    "1997","Ford","E350"
~~~
- Fields with embedded delimiters (e.g. comma) must be quoted.
~~~
    1997,Ford,E350,"Super, luxurious truck"
~~~
- Fields with double-quote characters must be quoted, and each of the embedded
double-quote characters must be represented by a pair of double-quote characters.
~~~
    1997,Ford,E350,"Super, ""luxurious"" truck"
~~~
- Fields with embedded line breaks are not supported, even when quoted.
~~~
    1997,Ford,E350,"Go get one now
    they are going fast"
~~~
- Spaces are considered part of a field and are not ignored.
~~~
    1997, Ford , E350
    not same as
    1997,Ford,E350
    but same as
    1997, "Ford" , E350
~~~
- If a header row is provided, it must contain column names for each of the fields.
~~~
    Year,Make,Model
    1997,Ford,E350
    2000,Mercury,Cougar
~~~

The current implementation of RCsvDS reads the entire CSV file content into memory before
RDataFrame starts processing it. Therefore, before creating a CSV RDataFrame, it is
important to check both how much memory is available and the size of the CSV file.

RCsvDS can handle empty cells and also allows the usage of the special keywords "NaN" and "nan" to
indicate `nan` values. If the column is of type double, these cells are stored internally as `nan`.
Empty cells and explicit `nan`-s inside columns of type Long64_t/bool are stored as zeros.
*/
// clang-format on

#include <ROOT/TSeq.hxx>
#include <ROOT/RCsvDS.hxx>
#include <ROOT/RRawFile.hxx>
#include <TError.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>

namespace ROOT {

namespace RDF {

std::string RCsvDS::AsString()
{
   return "CSV data source";
}

// Regular expressions for type inference
const TRegexp RCsvDS::fgIntRegex("^[-+]?[0-9]+$");
const TRegexp RCsvDS::fgDoubleRegex1("^[-+]?[0-9]+\\.[0-9]*$");
const TRegexp RCsvDS::fgDoubleRegex2("^[-+]?[0-9]*\\.[0-9]+$");
const TRegexp RCsvDS::fgDoubleRegex3("^[-+]?[0-9]*\\.[0-9]+[eEdDqQ][-+]?[0-9]+$");
const TRegexp RCsvDS::fgTrueRegex("^true$");
const TRegexp RCsvDS::fgFalseRegex("^false$");

const std::unordered_map<RCsvDS::ColType_t, std::string>
   RCsvDS::fgColTypeMap({{'O', "bool"}, {'D', "double"}, {'L', "Long64_t"}, {'T', "std::string"}});

bool RCsvDS::Readln(std::string &line)
{
   auto fnLeftTrim = [](std::string &s) {
      const auto N = s.size();
      std::size_t idxStart = 0;
      for (; idxStart < N && std::isspace(s[idxStart]); ++idxStart)
         ;
      if (idxStart)
         s.erase(0, idxStart);
   };

   auto fnRightTrim = [](std::string &s) {
      size_t nTrim = 0;
      for (auto itr = s.rbegin(); itr != s.rend() && std::isspace(*itr); ++itr, ++nTrim)
         ;
      if (nTrim)
         s.resize(s.size() - nTrim);
   };

   while (true) {
      const bool eof = !fCsvFile->Readln(line);
      if (eof)
         return false;
      fLineNumber++;
      if ((fMaxLineNumber >= 0) && (fLineNumber > fMaxLineNumber))
         return false;

      if (fOptions.fLeftTrim)
         fnLeftTrim(line);
      if (fOptions.fComment) {
         auto idxComment = line.find(fOptions.fComment);
         if (idxComment == 0)
            continue;
         if (idxComment != std::string::npos)
            line.resize(idxComment);
      }
      if (fOptions.fRightTrim)
         fnRightTrim(line);
      if (fOptions.fSkipBlankLines && line.empty())
         continue;

      return true;
   }
}

void RCsvDS::RewindToData()
{
   fCsvFile->Seek(fDataPos);
   fLineNumber = fDataLineNumber;
}

void RCsvDS::FillHeaders(const std::string &line)
{
   const auto columns = ParseColumns(line);

   if (!fOptions.fColumnNames.empty()) {
      if (fOptions.fColumnNames.size() != columns.size()) {
         auto msg = std::string("Error: passed ") + std::to_string(fOptions.fColumnNames.size()) +
                    " column names for a CSV file containing " + std::to_string(columns.size()) + " columns!";
         throw std::runtime_error(msg);
      }
      std::swap(fHeaders, fOptions.fColumnNames);
      return;
   }

   fHeaders.reserve(columns.size());
   for (auto &col : columns) {
      fHeaders.emplace_back(col);
   }
}

void RCsvDS::FillRecord(const std::string &line, Record_t &record)
{
   auto i = 0U;

   auto columns = ParseColumns(line);

   for (auto &col : columns) {
      auto colType = fColTypes[fHeaders[i]];

      switch (colType) {
      case 'D': {
         record.emplace_back(new double((col != "nan") ? std::stod(col) : std::numeric_limits<double>::quiet_NaN()));
         break;
      }
      case 'L': {
         if (col != "nan") {
            record.emplace_back(new Long64_t(std::stoll(col)));
         } else {
            fColContainingEmpty.insert(fHeaders[i]);
            record.emplace_back(new Long64_t(0));
         }
         break;
      }
      case 'O': {
         auto b = new bool();
         record.emplace_back(b);
         if (col != "nan") {
            std::istringstream(col) >> std::boolalpha >> *b;
         } else {
            fColContainingEmpty.insert(fHeaders[i]);
            *b = false;
         }
         break;
      }
      case 'T': {
         record.emplace_back(new std::string(col));
         break;
      }
      }
      ++i;
   }
}

void RCsvDS::GenerateHeaders(size_t size)
{
   if (!fOptions.fColumnNames.empty()) {
      if (fOptions.fColumnNames.size() != size) {
         auto msg = std::string("Error: passed ") + std::to_string(fOptions.fColumnNames.size()) +
                    " column names for a CSV file containing " + std::to_string(size) + " columns!";
         throw std::runtime_error(msg);
      }
      std::swap(fHeaders, fOptions.fColumnNames);
      return;
   }

   fHeaders.reserve(size);
   for (size_t i = 0u; i < size; ++i) {
      fHeaders.push_back("Col" + std::to_string(i));
   }
}

std::vector<void *> RCsvDS::GetColumnReadersImpl(std::string_view, const std::type_info &)
{
   return {};
}

void RCsvDS::ValidateColTypes(std::vector<std::string> &columns) const
{
   for (const auto &col : fColTypes) {
      if (!HasColumn(col.first)) {
         std::string msg = "There is no column with name \"" + col.first + "\".";
         if (!fOptions.fHeaders) {
            msg += "\nSince the input csv file does not contain headers, valid column names";
            msg += " are [\"Col0\", ..., \"Col" + std::to_string(columns.size() - 1) + "\"].";
         }
         throw std::runtime_error(msg);
      }
      if (std::string("ODLT").find(col.second) == std::string::npos) {
         std::string msg = "Type alias '" + std::string(1, col.second) + "' is not supported.\n";
         msg += "Supported type aliases are 'O' for boolean, 'D' for double, 'L' for Long64_t, 'T' for std::string.";
         throw std::runtime_error(msg);
      }
   }
}

void RCsvDS::InferColTypes(std::vector<std::string> &columns)
{
   const auto second_line = fCsvFile->GetFilePos();

   for (auto i = 0u; i < columns.size(); ++i) {
      const auto userSpecifiedType = fColTypes.find(fHeaders[i]);
      if (userSpecifiedType != fColTypes.end()) {
         fColTypesList.push_back(userSpecifiedType->second);
         continue;
      }

      // read <=10 extra lines until a non-empty cell on this column is found, so that type is determined
      for (auto extraRowsRead = 0u; extraRowsRead < 10u && columns[i] == "nan"; ++extraRowsRead) {
         std::string line;
         if (!Readln(line))
            break; // EOF
         const auto temp_columns = ParseColumns(line);
         if (temp_columns[i] != "nan")
            columns[i] = temp_columns[i]; // will break the loop in the next iteration
      }
      // reset the reading from the second line, because the first line is already loaded in `columns`
      fCsvFile->Seek(second_line);

      if (columns[i] == "nan") {
         // could not find a non-empty value, default to double
         fColTypes[fHeaders[i]] = 'D';
         fColTypesList.push_back('D');
      } else {
         InferType(columns[i], i);
      }
   }
}

void RCsvDS::InferType(const std::string &col, unsigned int idxCol)
{
   ColType_t type;
   int dummy;

   if (fgIntRegex.Index(col, &dummy) != -1) {
      type = 'L'; // Long64_t
   } else if (fgDoubleRegex1.Index(col, &dummy) != -1 || fgDoubleRegex2.Index(col, &dummy) != -1 ||
              fgDoubleRegex3.Index(col, &dummy) != -1) {
      type = 'D'; // double
   } else if (fgTrueRegex.Index(col, &dummy) != -1 || fgFalseRegex.Index(col, &dummy) != -1) {
      type = 'O'; // bool
   } else {       // everything else is a string
      type = 'T'; // std::string
   }
   // TODO: Date

   fColTypes[fHeaders[idxCol]] = type;
   fColTypesList.push_back(type);
}

std::vector<std::string> RCsvDS::ParseColumns(const std::string &line)
{
   std::vector<std::string> columns;

   for (size_t i = 0; i < line.size(); ++i) {
      i = ParseValue(line, columns, i);
   }

   return columns;
}

size_t RCsvDS::ParseValue(const std::string &line, std::vector<std::string> &columns, size_t i)
{
   std::string val;
   bool quoted = false;
   const size_t prevPos = i; // used to check if cell is empty

   for (; i < line.size(); ++i) {
      if (line[i] == fOptions.fDelimiter && !quoted) {
         break;
      } else if (line[i] == '"') {
         // Keep just one quote for escaped quotes, none for the normal quotes
         if (line[i + 1] != '"') {
            quoted = !quoted;
         } else {
            val += line[++i];
         }
      } else {
         val += line[i];
      }
   }

   if (prevPos == i || val == "nan" || val == "NaN") // empty cell or explicit nan/NaN
      columns.emplace_back("nan");
   else
      columns.emplace_back(std::move(val));

   // if the line ends with the delimiter, we need to append the default column value
   // for the _next_, last column that won't be parsed (because we are out of characters)
   if (i == line.size() - 1 && line[i] == fOptions.fDelimiter)
      columns.emplace_back("nan");

   return i;
}

void RCsvDS::Construct()
{
   std::string line;

   if (fOptions.fSkipLastNLines) {
      // It is possible to not read the file twice, but the implementation would be more complicated
      std::int64_t nLines = 0;
      std::string tmp;
      while (fCsvFile->Readln(tmp))
         nLines++;
      if (nLines < fOptions.fSkipLastNLines) {
         std::string msg = "Error: too many footer lines to skip in CSV file ";
         msg += fCsvFile->GetUrl();
         throw std::runtime_error(msg);
      }
      fCsvFile->Seek(0);
      fMaxLineNumber = nLines - fOptions.fSkipLastNLines;
   }

   for (std::int64_t i = 0; i < fOptions.fSkipFirstNLines; ++i) {
      if (!fCsvFile->Readln(line))
         break;
      fLineNumber++;
   }

   // Read the headers if present
   if (fOptions.fHeaders) {
      if (Readln(line)) {
         FillHeaders(line);
      } else {
         std::string msg = "Error reading headers of CSV file ";
         msg += fCsvFile->GetUrl();
         throw std::runtime_error(msg);
      }
   }

   fDataPos = fCsvFile->GetFilePos();
   fDataLineNumber = fLineNumber;
   if (Readln(line)) {
      auto columns = ParseColumns(line);

      // Generate headers if not present
      if (!fOptions.fHeaders) {
         GenerateHeaders(columns.size());
      }

      // Ensure user is trying to set types only of existing columns
      ValidateColTypes(columns);

      // Infer types of columns with first record
      InferColTypes(columns);

      // rewind
      RewindToData();
   } else {
      std::string msg = "Could not infer column types of CSV file ";
      msg += fCsvFile->GetUrl();
      throw std::runtime_error(msg);
   }
}

////////////////////////////////////////////////////////////////////////
/// Constructor to create a CSV RDataSource for RDataFrame.
/// \param[in] fileName Path or URL of the CSV file.
/// \param[in] options File parsing settings
RCsvDS::RCsvDS(std::string_view fileName, const ROptions &options)
   : fOptions(options), fCsvFile(ROOT::Internal::RRawFile::Create(fileName))
{
   std::swap(fColTypes, fOptions.fColumnTypes);

   Construct();
}

////////////////////////////////////////////////////////////////////////
/// Constructor to create a CSV RDataSource for RDataFrame.
/// \param[in] fileName Path or URL of the CSV file.
/// \param[in] readHeaders `true` if the CSV file contains headers as first row, `false` otherwise
///                        (default `true`).
/// \param[in] delimiter Delimiter character (default ',').
/// \param[in] linesChunkSize bunch of lines to read, use -1 to read all
/// \param[in] colTypes Allows users to manually specify column types. Accepts an unordered map with keys being
///                     column names, values being type specifiers ('O' for boolean, 'D' for double, 'L' for
///                     Long64_t, 'T' for std::string)
RCsvDS::RCsvDS(std::string_view fileName, bool readHeaders, char delimiter, Long64_t linesChunkSize,
               std::unordered_map<std::string, char> &&colTypes)
   : fCsvFile(ROOT::Internal::RRawFile::Create(fileName)), fColTypes(std::move(colTypes))
{
   fOptions.fHeaders = readHeaders;
   fOptions.fDelimiter = delimiter;
   fOptions.fLinesChunkSize = linesChunkSize;

   Construct();
}

void RCsvDS::FreeRecords()
{
   for (auto &record : fRecords) {
      for (size_t i = 0; i < record.size(); ++i) {
         void *p = record[i];
         const auto colType = fColTypes[fHeaders[i]];
         switch (colType) {
         case 'D': {
            delete static_cast<double *>(p);
            break;
         }
         case 'L': {
            delete static_cast<Long64_t *>(p);
            break;
         }
         case 'O': {
            delete static_cast<bool *>(p);
            break;
         }
         case 'T': {
            delete static_cast<std::string *>(p);
            break;
         }
         }
      }
   }
   fRecords.clear();
}

////////////////////////////////////////////////////////////////////////
/// Destructor.
RCsvDS::~RCsvDS()
{
   FreeRecords();
}

void RCsvDS::Finalize()
{
   RewindToData();
   fProcessedLines = 0ULL;
   fEntryRangesRequested = 0ULL;
   FreeRecords();
}

const std::vector<std::string> &RCsvDS::GetColumnNames() const
{
   return fHeaders;
}

std::vector<std::pair<ULong64_t, ULong64_t>> RCsvDS::GetEntryRanges()
{
   // Read records and store them in memory
   auto linesToRead = fOptions.fLinesChunkSize;
   FreeRecords();

   std::string line;
   while ((-1LL == fOptions.fLinesChunkSize || 0 != linesToRead) && Readln(line)) {
      fRecords.emplace_back();
      FillRecord(line, fRecords.back());
      --linesToRead;
   }

   if (!fColContainingEmpty.empty()) {
      std::string msg = "";
      for (const auto &col : fColContainingEmpty) {
         const auto colT = GetTypeName(col);
         msg += "Column \"" + col + "\" of type " + colT + " contains empty cell(s) or NaN(s).\n";
         msg += "There is no `nan` equivalent for type " + colT + ", hence ";
         msg += std::string(colT == "Long64_t" ? "`0`" : "`false`") + " is stored.\n";
      }
      msg += "Please manually set the column type to `double` (with `D`) in `FromCSV` to read NaNs instead.\n";
      Warning("RCsvDS", "%s", msg.c_str());
   }

   if (gDebug > 0) {
      if (fOptions.fLinesChunkSize == -1LL) {
         Info("GetEntryRanges", "Attempted to read entire CSV file into memory, %zu lines read", fRecords.size());
      } else {
         Info("GetEntryRanges", "Attempted to read chunk of %" PRId64 " lines of CSV file into memory, %zu lines read",
              fOptions.fLinesChunkSize, fRecords.size());
      }
   }

   std::vector<std::pair<ULong64_t, ULong64_t>> entryRanges;
   const auto nRecords = fRecords.size();
   if (0 == nRecords)
      return entryRanges;

   const auto chunkSize = nRecords / fNSlots;
   const auto remainder = 1U == fNSlots ? 0 : nRecords % fNSlots;
   auto start = fProcessedLines;
   auto end = start;

   for (auto i : ROOT::TSeqU(fNSlots)) {
      start = end;
      end += chunkSize;
      entryRanges.emplace_back(start, end);
      (void)i;
   }
   entryRanges.back().second += remainder;

   fProcessedLines += nRecords;
   fEntryRangesRequested++;

   return entryRanges;
}

RCsvDS::ColType_t RCsvDS::GetType(std::string_view colName) const
{
   if (!HasColumn(colName)) {
      std::string msg = "The dataset does not have column ";
      msg += colName;
      throw std::runtime_error(msg);
   }

   return fColTypes.at(colName.data());
}

std::string RCsvDS::GetTypeName(std::string_view colName) const
{
   return fgColTypeMap.at(GetType(colName));
}

bool RCsvDS::HasColumn(std::string_view colName) const
{
   return fHeaders.end() != std::find(fHeaders.begin(), fHeaders.end(), colName);
}

bool RCsvDS::SetEntry(unsigned int slot, ULong64_t entry)
{
   // Here we need to normalise the entry to the number of lines we already processed.
   const auto offset = (fEntryRangesRequested - 1) * fOptions.fLinesChunkSize;
   const auto recordPos = entry - offset;
   int colIndex = 0;
   for (auto &colType : fColTypesList) {
      auto dataPtr = fRecords[recordPos][colIndex];
      switch (colType) {
      case 'D': {
         fDoubleEvtValues[colIndex][slot] = *static_cast<double *>(dataPtr);
         break;
      }
      case 'L': {
         fLong64EvtValues[colIndex][slot] = *static_cast<Long64_t *>(dataPtr);
         break;
      }
      case 'O': {
         fBoolEvtValues[colIndex][slot] = *static_cast<bool *>(dataPtr);
         break;
      }
      case 'T': {
         fStringEvtValues[colIndex][slot] = *static_cast<std::string *>(dataPtr);
         break;
      }
      }
      colIndex++;
   }
   return true;
}

void RCsvDS::SetNSlots(unsigned int nSlots)
{
   assert(0U == fNSlots && "Setting the number of slots even if the number of slots is different from zero.");

   fNSlots = nSlots;

   const auto nColumns = fHeaders.size();
   // Initialize the entire set of addresses
   fColAddresses.resize(nColumns, std::vector<void *>(fNSlots, nullptr));

   // Initialize the per event data holders
   fDoubleEvtValues.resize(nColumns, std::vector<double>(fNSlots));
   fLong64EvtValues.resize(nColumns, std::vector<Long64_t>(fNSlots));
   fStringEvtValues.resize(nColumns, std::vector<std::string>(fNSlots));
   fBoolEvtValues.resize(nColumns, std::deque<bool>(fNSlots));
}

std::string RCsvDS::GetLabel()
{
   return "RCsv";
}

RDataFrame FromCSV(std::string_view fileName, const RCsvDS::ROptions &options)
{
   ROOT::RDataFrame rdf(std::make_unique<RCsvDS>(fileName, options));
   return rdf;
}

RDataFrame FromCSV(std::string_view fileName, bool readHeaders, char delimiter, Long64_t linesChunkSize,
                   std::unordered_map<std::string, char> &&colTypes)
{
   ROOT::RDataFrame rdf(
      std::make_unique<RCsvDS>(fileName, readHeaders, delimiter, linesChunkSize, std::move(colTypes)));
   return rdf;
}

} // namespace RDF

} // namespace ROOT

std::unique_ptr<ROOT::Detail::RDF::RColumnReaderBase>
ROOT::RDF::RCsvDS::GetColumnReaders(unsigned int slot, std::string_view colName, const std::type_info &tid)
{
   const auto colType = GetType(colName);

   if ((colType == 'D' && typeid(double) != tid) || (colType == 'L' && typeid(Long64_t) != tid) ||
       (colType == 'T' && typeid(std::string) != tid) || (colType == 'O' && typeid(bool) != tid)) {
      std::string err = "The type selected for column \"";
      err += colName;
      err += "\" does not correspond to column type, which is ";
      err += fgColTypeMap.at(colType);
      throw std::runtime_error(err);
   }

   const auto &colNames = GetColumnNames();
   const auto index = std::distance(colNames.begin(), std::find(colNames.begin(), colNames.end(), colName));
   auto &val = fColAddresses[index][slot];

   if (tid == typeid(double)) {
      val = &fDoubleEvtValues[index][slot];
   } else if (tid == typeid(Long64_t)) {
      val = &fLong64EvtValues[index][slot];
   } else if (tid == typeid(std::string)) {
      val = &fStringEvtValues[index][slot];
   } else {
      val = &fBoolEvtValues[index][slot];
   }

   return std::make_unique<ROOT::Internal::RDF::RCsvDSColumnReader>(val, tid, *this, slot);
}

ROOT::Internal::RDF::RCsvDSColumnReader::RCsvDSColumnReader(void *valuePtr, const std::type_info &tid,
                                                            ROOT::RDF::RCsvDS &ds, unsigned int slot)
   : fValuePtr(valuePtr), fTypeInfo(tid), fDS(ds), fSlot(slot), fLastEntry(std::numeric_limits<std::uint64_t>::max())
{
   if (fTypeInfo == typeid(double)) {
      fValueSize = sizeof(double);
   } else if (fTypeInfo == typeid(Long64_t)) {
      fValueSize = sizeof(Long64_t);
   } else if (fTypeInfo == typeid(std::string)) {
      fValueSize = sizeof(std::string);
   } else if (fTypeInfo == typeid(bool)) {
      fValueSize = sizeof(bool);
   } else {
      throw std::runtime_error("Could not match column reader type information with expected type information.");
   }
}

void ROOT::Internal::RDF::RCsvDSColumnReader::LoadImpl(const ROOT::Internal::RDF::RMaskedEntryRange &mask)
{
   if (fLastEntry == mask.GetFirstEntry())
      return;

   if (fTypeInfo == typeid(double)) {
      auto arr = std::make_shared<ROOT::RVec<double>>(mask.GetBulkSize());
      fCachedArrayBegin = reinterpret_cast<std::byte *>(arr->data());
      fCachedArray = std::move(arr);
   } else if (fTypeInfo == typeid(Long64_t)) {
      auto arr = std::make_shared<ROOT::RVec<Long64_t>>(mask.GetBulkSize());
      fCachedArrayBegin = reinterpret_cast<std::byte *>(arr->data());
      fCachedArray = std::move(arr);
   } else if (fTypeInfo == typeid(std::string)) {
      auto arr = std::make_shared<ROOT::RVec<std::string>>(mask.GetBulkSize());
      fCachedArrayBegin = reinterpret_cast<std::byte *>(arr->data());
      fCachedArray = std::move(arr);
   } else if (fTypeInfo == typeid(bool)) {
      auto arr = std::make_shared<ROOT::RVec<bool>>(mask.GetBulkSize());
      fCachedArrayBegin = reinterpret_cast<std::byte *>(arr->data());
      fCachedArray = std::move(arr);
   } else {
      throw std::runtime_error("Could not match column reader type information with expected type information.");
   }

   auto bulkSize = mask.GetBulkSize();
   const auto bulkBeginEntry = mask.GetFirstEntry();
   for (decltype(bulkSize) idx = 0; idx < bulkSize; idx++) {
      if (!mask[idx])
         continue;
      fDS.SetEntry(fSlot, bulkBeginEntry + idx);
      if (fTypeInfo == typeid(double)) {
         std::static_pointer_cast<ROOT::RVec<double>>(fCachedArray)->at(idx) = *static_cast<double *>(fValuePtr);
      } else if (fTypeInfo == typeid(Long64_t)) {
         std::static_pointer_cast<ROOT::RVec<Long64_t>>(fCachedArray)->at(idx) = *static_cast<Long64_t *>(fValuePtr);
      } else if (fTypeInfo == typeid(std::string)) {
         std::static_pointer_cast<ROOT::RVec<std::string>>(fCachedArray)->at(idx) =
            *static_cast<std::string *>(fValuePtr);
      } else if (fTypeInfo == typeid(bool)) {
         std::static_pointer_cast<ROOT::RVec<bool>>(fCachedArray)->at(idx) = *static_cast<bool *>(fValuePtr);
      } else {
         throw std::runtime_error("Could not match column reader type information with expected type information.");
      }
   }

   fLastEntry = mask.GetFirstEntry();
}

void *ROOT::Internal::RDF::RCsvDSColumnReader::GetImpl(std::size_t entryInBulk)
{
   return fCachedArrayBegin + entryInBulk * fValueSize;
}
