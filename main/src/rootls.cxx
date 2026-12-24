// \file rootls.cxx
///
/// Native implementation of rootls, partially based on rootls.py.
///
/// \author Giacomo Parolini <giacomo.parolini@cern.ch>
/// \date 2025-06-27

/*************************************************************************
 * Copyright (C) 1995-2020, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "logging.hxx"
#include "optparse.hxx"
#include "RootObjTree.hxx"
#include "RootObjTree.cxx"

#include <TBranch.h>
#include <TError.h>
#include <TFile.h>
#include <TKey.h>
#include <TTree.h>

#include <ROOT/StringUtils.hxx>
#include <ROOT/RError.hxx>
#include <ROOT/RNTuple.hxx>
#include <ROOT/RNTupleReader.hxx>
#include <ROOT/RNTupleAttrReading.hxx>

#if defined(R__UNIX)
#include <sys/ioctl.h>
#include <unistd.h>
#elif defined(R__WIN32)
#define WIN32_LEAN_AND_MEAN
#define VC_EXTRALEAN
#include <windows.h>
#undef GetClassName
#endif

using namespace ROOT::CmdLine;

static const char *const kAnsiNone = "\x1B[0m";
static const char *const kAnsiGreen = "\x1B[32m";
static const char *const kAnsiBlue = "\x1B[34m";
static const char *const kAnsiBold = "\x1B[1m";

static const char *const kDescription = R"(Display ROOT files contents in the terminal.

Examples:
- rootls example.root
  Display contents of the ROOT file 'example.root'.

- rootls example.root:dir
  Display contents of the directory 'dir' from the ROOT file 'example.root'.

- rootls example.root:*
  Display contents of the ROOT file 'example.root' and his subdirectories.

- rootls file1.root file2.root
  Display contents of ROOT files 'file1.root' and 'file2.root'.

- rootls *.root
  Display contents of ROOT files whose name ends with '.root'.

- rootls -1 example.root
  Display contents of the ROOT file 'example.root' in one column.

- rootls -l example.root
  Display contents of the ROOT file 'example.root' and use a long listing format.

- rootls -t example.root
  Display contents of the ROOT file 'example.root', use a long listing format and print trees recursively.

- rootls -r example.root
  Display contents of the ROOT file 'example.root', traversing recursively any TDirectory.)";

static const char *Color(const char *col)
{
#if defined(R__WIN32)
   return "";
#else
   const static bool isTerm = isatty(STDOUT_FILENO);
   if (isTerm)
      return col;
   return "";
#endif
}

static bool ClassInheritsFrom(const char *class_, const char *baseClass)
{
   const auto *cl = TClass::GetClass(class_);
   const bool inherits = cl && cl->InheritsFrom(baseClass);
   return inherits;
}

struct RootLsArgs {
   enum EFlags {
      kNone = 0x0,
      kOneColumn = 0x1,
      kLongListing = 0x2,
      kTreeListing = 0x4,
      kRNTupleListing = 0x8,
      kRecursiveListing = 0x10,
      kForceAllCycles = 0x20,
   };

   std::uint32_t fFlags = 0;
   std::vector<RootSource> fSources;
   std::string fHelp;
};

struct V2i {
   int x, y;
};

static V2i GetTerminalSize()
{
   int columns = 80, rows = 25;
#if defined(R__UNIX)
   {
      winsize w;
      if (::ioctl(STDIN_FILENO, TIOCGWINSZ, &w) == 0 || ::ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 ||
          ::ioctl(STDERR_FILENO, TIOCGWINSZ, &w) == 0) {
         rows = w.ws_row;
         columns = w.ws_col;
      }
   }
#elif defined(R__WINDOWS)
   {
      CONSOLE_SCREEN_BUFFER_INFO csbi;
      if (::GetConsoleScreenBufferInfo(::GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
         columns = csbi.srWindow.Right - csbi.srWindow.Left + 1;
         rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
      }
   }
#endif
   return {columns, rows};
}

using Indent = int;

static void PrintIndent(std::ostream &stream, Indent indent)
{
   for (int i = 0; i < indent; ++i) {
      stream << ' ';
   }
}

static void PrintDatime(std::ostream &stream, const TDatime &datime)
{
   static const char *kMonths[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
   int monthNo = datime.GetMonth() - 1;
   const char *month = monthNo >= 0 && monthNo < 12 ? kMonths[monthNo] : "???";
   std::ios defaultFmt(nullptr);
   stream << month << ' ';
   stream << std::right << std::setfill('0') << std::setw(2) << datime.GetDay() << ' ';
   stream << std::setw(2) << datime.GetHour() << ':' << datime.GetMinute() << ' ' << datime.GetYear() << ' ';
   stream.copyfmt(defaultFmt);
}

// NOTE: T may be a TTree or a TBranch
template <typename T>
static void PrintTTree(std::ostream &stream, T &tree, Indent indent)
{
   TObjArray *branches = tree.GetListOfBranches();
   std::size_t maxNameLen = 0, maxTitleLen = 0;
   for (int i = 0; i < branches->GetEntries(); ++i) {
      TBranch *branch = static_cast<TBranch *>((*branches)[i]);
      maxNameLen = std::max(maxNameLen, strlen(branch->GetName()));
      maxTitleLen = std::max(maxTitleLen, strlen(branch->GetTitle()));
   }
   maxNameLen += 2;
   maxTitleLen += 4;

   for (int i = 0; i < branches->GetEntries(); ++i) {
      TBranch *branch = static_cast<TBranch *>((*branches)[i]);
      PrintIndent(stream, indent);
      stream << std::left << std::setw(maxNameLen) << branch->GetName();
      std::string titleStr = std::string("\"") + branch->GetTitle() + "\"";
      stream << std::setw(maxTitleLen) << titleStr;
      stream << std::setw(1) << branch->GetTotBytes();
      stream << '\n';
      PrintTTree(stream, *branch, indent + 2);
   }
}

static void PrintClusters(std::ostream &stream, TTree &tree, Indent indent)
{
   PrintIndent(stream, indent);
   stream << Color(kAnsiBold) << "Cluster INCLUSIVE ranges:\n" << Color(kAnsiNone);

   std::size_t nTotClusters = 0;
   auto clusterIt = tree.GetClusterIterator(0);
   auto clusterStart = clusterIt();
   const auto nEntries = tree.GetEntries();
   while (clusterStart < nEntries) {
      PrintIndent(stream, indent);
      stream << " - # " << nTotClusters << ": [" << clusterStart << ", " << clusterIt.GetNextEntry() - 1 << "]\n";
      ++nTotClusters;
      clusterStart = clusterIt();
   }
   PrintIndent(stream, indent);
   stream << Color(kAnsiBold) << "The total number of clusters is " << nTotClusters << "\n";
}

// Prints an RNTuple field tree recursively.
static void PrintRNTuple(std::ostream &stream, const ROOT::RNTupleDescriptor &desc, Indent indent,
                         const ROOT::RFieldDescriptor &rootField, std::size_t minNameLen = 0,
                         std::size_t minTypeLen = 0)
{
   std::size_t maxNameLen = 0, maxTypeLen = 0;
   std::vector<const ROOT::RFieldDescriptor *> fields;
   fields.reserve(rootField.GetLinkIds().size());
   for (const auto &field : desc.GetFieldIterable(rootField.GetId())) {
      fields.push_back(&field);
      maxNameLen = std::max(maxNameLen, field.GetFieldName().length());
      maxTypeLen = std::max(maxTypeLen, field.GetTypeName().length());
   }
   maxNameLen = std::max(minNameLen, maxNameLen + 2);
   maxTypeLen = std::max(minTypeLen, maxTypeLen + 4);

   std::sort(fields.begin(), fields.end(),
             [](const auto &a, const auto &b) { return a->GetFieldName() < b->GetFieldName(); });

   // To aid readability a bit, we use a '.' fill for all nested subfields.
   const char fillChar = minNameLen == 0 ? ' ' : '.';
   for (const auto *field : fields) {
      PrintIndent(stream, indent);
      stream << std::left << std::setfill(fillChar) << std::setw(maxNameLen) << field->GetFieldName();
      stream << std::setfill(' ') << std::setw(maxTypeLen) << field->GetTypeName();
      if (!field->GetFieldDescription().empty()) {
         std::string descStr = '"' + field->GetFieldDescription() + '"';
         stream << std::setw(1) << descStr;
      }
      stream << '\n';
      PrintRNTuple(stream, desc, indent + 2, *field, maxNameLen - 2, maxTypeLen - 2);
   }
}

static void PrintChildrenDetailed(std::ostream &stream, const RootObjTree &tree, NodeIdx_t nodeIdx, std::uint32_t flags,
                                  Indent indent, std::size_t minNameLen = 0, std::size_t minClassLen = 0);

/// Prints a `ls -l`-like output:
///
/// $ rootls -l https://root.cern/files/tutorials/hsimple.root
/// TProfile  Jun 30 23:59 2018 hprof;1  "Profile of pz versus px"
/// TH1F      Jun 30 23:59 2018 hpx;1    "This is the px distribution"
/// TH2F      Jun 30 23:59 2018 hpxpy;1  "py vs px"
/// TNtuple   Jun 30 23:59 2018 ntuple;1 "Demo ntuple"
///
/// \param stream The output stream to print to
/// \param tree The node tree
/// \param nodesBegin The first node to be printed
/// \param nodesEnd The last node to be printed
/// \param flags A bitmask of RootLsArgs::Flags that influence how stuff is printed
/// \param indent Each line of the output will have these many leading whitespaces
static void PrintNodesDetailed(std::ostream &stream, const RootObjTree &tree,
                               std::vector<NodeIdx_t>::const_iterator nodesBegin,
                               std::vector<NodeIdx_t>::const_iterator nodesEnd, std::uint32_t flags, Indent indent,
                               std::size_t minNameLen = 0, std::size_t minClassLen = 0)
{
   std::size_t maxClassLen = 0, maxNameLen = 0;
   for (auto childIt = nodesBegin; childIt != nodesEnd; ++childIt) {
      const auto &child = tree.fNodes[*childIt];
      maxClassLen = std::max(maxClassLen, child.fClassName.length());
      maxNameLen = std::max(maxNameLen, child.fName.length());
   }
   maxClassLen = std::max(minClassLen, maxClassLen + 2);
   maxNameLen = std::max(minNameLen, maxNameLen + 2);

   for (auto childIt = nodesBegin; childIt != nodesEnd; ++childIt) {
      NodeIdx_t childIdx = *childIt;
      const auto &child = tree.fNodes[childIdx];

      const char *cycleStr = "";
      // If this key is the first one in the list, or if it has a different name than the previous one, it means that
      // it's the first object of that kind in the list.
      if (childIt == nodesBegin || child.fName != tree.fNodes[childIdx - 1].fName) {
         // Then we check the following key. If the current key is not the last key in the list and if the following key
         // has the same name, then it means it's another cycle of the same object. Thus, it's gonna be a backup cycle
         // of the same object. Otherwise, it's just a key with one cycle so we don't need to print information two
         // distinguish between different cycles of the same key.
         if (std::next(childIt) != nodesEnd && child.fName == tree.fNodes[childIdx + 1].fName) {
            cycleStr = "[current cycle]";
         }
      } else {
         // This key is a subsequent cycle of a previous key
         cycleStr = "[backup cycle]";
      }

      PrintIndent(stream, indent);
      stream << std::left;
      stream << Color(kAnsiBold) << std::setw(maxClassLen) << child.fClassName << Color(kAnsiNone);
      PrintDatime(stream, child.fKey->GetDatime());
      std::string namecycle = child.fName + ';' + std::to_string(child.fKey->GetCycle());
      stream << std::left << std::setw(maxNameLen) << namecycle;
      stream << " \"" << child.fKey->GetTitle() << "\" " << cycleStr;
      stream << '\n';

      if (flags & RootLsArgs::kTreeListing) {
         if (ClassInheritsFrom(child.fClassName.c_str(), "TTree")) {
            TTree *ttree = child.fKey->ReadObject<TTree>();
            if (ttree) {
               PrintIndent(stream, indent + 2);
               stream << "Entries: " << ttree->GetEntries() << '\n';
               PrintTTree(stream, *ttree, indent + 2);
               PrintClusters(stream, *ttree, indent + 2);
            }
         }
      }
      if (flags & RootLsArgs::kRNTupleListing) {
         if (ClassInheritsFrom(child.fClassName.c_str(), "ROOT::RNTuple")) {
            auto *rntuple = child.fKey->ReadObject<ROOT::RNTuple>();
            if (rntuple) {
               auto reader = ROOT::RNTupleReader::Open(*rntuple);
               const auto &desc = reader->GetDescriptor();
               PrintRNTuple(stream, desc, indent + 2, desc.GetFieldZero());

               // print any linked attributes
               for (const auto &attrSetDesc : desc.GetAttrSetIterable()) {
                  try {
                     auto attrReader = reader->OpenAttributeSet(attrSetDesc.GetName());
                     const auto &attrDesc = attrReader->GetDescriptor();
                     PrintIndent(stream, indent + 2);
                     stream << std::left;
                     stream << Color(kAnsiBold) << std::setw(maxClassLen - 1) << child.fClassName << "[Attr "
                            << attrSetDesc.GetSchemaVersionMajor() << '.' << attrSetDesc.GetSchemaVersionMinor() << "] "
                            << Color(kAnsiNone);
                     stream << std::left << std::setw(maxNameLen - 2) << attrSetDesc.GetName() << '\n';
                     // Do not print the internal fields of the attribute set, only the user-defined ones.
                     const auto &linkIds = attrDesc.GetFieldZero().GetLinkIds();
                     using namespace ROOT::Internal::RNTupleAttributes;
                     if (linkIds.size() <= kMetaFieldIndex_UserData) {
                        Err() << "RNTuple attribute set " << desc.GetName() << ":" << attrSetDesc.GetName()
                              << " has an invalid schema: skipping.\n";
                        continue;
                     }
                     const auto &userDataRoot = attrDesc.GetFieldDescriptor(linkIds[kMetaFieldIndex_UserData]);
                     PrintRNTuple(stream, attrDesc, indent + 4, userDataRoot);
                  } catch (const ROOT::RException &ex) {
                     Err() << "failed to read RNTuple attribute set " << desc.GetName() << ":" << attrSetDesc.GetName()
                           << "\n";
                  }
               }
            } else {
               Err() << "failed to read RNTuple object: " << child.fName << "\n";
            }
         }
      }
      if ((flags & RootLsArgs::kRecursiveListing) && ClassInheritsFrom(child.fClassName.c_str(), "TDirectory")) {
         PrintChildrenDetailed(stream, tree, childIdx, flags, indent + 2, maxNameLen - 2, maxClassLen - 2);
      }
   }
   stream << std::flush;
}

/// \param nodeIdx The index of the node whose children should be printed
static void PrintChildrenDetailed(std::ostream &stream, const RootObjTree &tree, NodeIdx_t nodeIdx, std::uint32_t flags,
                                  Indent indent, std::size_t minNameLen, std::size_t minClassLen)
{

   const auto &node = tree.fNodes[nodeIdx];
   if (node.fNChildren == 0)
      return;

   std::vector<NodeIdx_t> children(node.fNChildren);
   std::iota(children.begin(), children.end(), node.fFirstChild);
   PrintNodesDetailed(stream, tree, children.begin(), children.end(), flags, indent, minNameLen, minClassLen);
}

// Prints all children of `nodeIdx`-th node in a ls-like fashion.
static void PrintChildrenInColumns(std::ostream &stream, const RootObjTree &tree, NodeIdx_t nodeIdx,
                                   std::uint32_t flags, Indent indent);

// Prints a `ls`-like output
static void PrintNodesInColumns(std::ostream &stream, const RootObjTree &tree,
                                std::vector<NodeIdx_t>::const_iterator nodesBegin,
                                std::vector<NodeIdx_t>::const_iterator nodesEnd, std::uint32_t flags, Indent indent)
{
   const bool displayAllCycles = (flags & RootLsArgs::kForceAllCycles);

   // Calculate number of nodes, min and max name length
   std::size_t minElemWidth = std::numeric_limits<std::size_t>::max();
   std::size_t maxElemWidth = 0;
   std::vector<NodeIdx_t> uniqueNodes;
   std::string_view prevNodeName;
   for (auto it = nodesBegin; it != nodesEnd; ++it) {
      NodeIdx_t nodeIdx = *it;
      const auto &node = tree.fNodes[nodeIdx];
      // De-duplicate node names (we only print one name even if the node has multiple cycles - unless we have the
      // kForceAllCycles flag active)
      if (!displayAllCycles && node.fName == prevNodeName)
         continue;
      uniqueNodes.push_back(nodeIdx);
      auto elemWidth = node.fName.length();
      if (displayAllCycles) {
         // If we're displaying the cycles we need to keep that in mind for calculating the column widths.
         const auto cycleLen = std::to_string(node.fCycle).length();
         elemWidth += cycleLen + 1; // +1 to account for the ';'
      }
      minElemWidth = std::min(elemWidth, minElemWidth);
      maxElemWidth = std::max(elemWidth, maxElemWidth);
      prevNodeName = node.fName;
   }

   const auto nNodes = uniqueNodes.size();
   if (nNodes == 0)
      return;

   V2i terminalSize = GetTerminalSize();
   terminalSize.x -= indent;
   const int minCharsBetween = 2;
   minElemWidth += minCharsBetween;
   maxElemWidth += minCharsBetween;

   // Figure out how many columns do we need
   std::size_t nCols = 0;
   std::vector<int> colWidths;
   const bool oneColumn = (flags & RootLsArgs::kOneColumn);
   if (maxElemWidth > static_cast<std::size_t>(terminalSize.x) || oneColumn) {
      nCols = 1;
      colWidths = {1};
   } else {
      // Start with the max possible number of columns and reduce it until it fits
      nCols = std::min<int>(nNodes, terminalSize.x / static_cast<int>(minElemWidth));
      while (1) {
         int totWidth = 0;

         // Find maximum width of each column
         for (auto colIdx = 0u; colIdx < nCols; ++colIdx) {
            int width = 0;
            for (auto j = 0u; j < nNodes; ++j) {
               if ((j % nCols) == colIdx) {
                  NodeIdx_t childIdx = nodesBegin[j];
                  const RootObjNode &child = tree.fNodes[childIdx];
                  auto nameLen = child.fName.length();
                  if (displayAllCycles) {
                     const auto cycleLen = std::to_string(child.fCycle).length();
                     nameLen += cycleLen + 1; // +1 to account for the ';'
                  }
                  width = std::max<int>(width, nameLen + minCharsBetween);
               }
            }

            totWidth += width;
            if (totWidth > terminalSize.x) {
               --nCols;
               colWidths.clear();
               break;
            }

            colWidths.push_back(width);
         }

         if (!colWidths.empty())
            break;

         // The loop should always end at some point given the check on maxElemWidth <= terminalSize.x
         assert(nCols > 0);
      }
   }

   //// Do the actual printing

   const bool isTerminal = terminalSize.x + terminalSize.y > 0;

   auto curCol = 0u;
   for (auto i = 0u; i < nNodes; ++i) {
      NodeIdx_t childIdx = uniqueNodes[i];
      const auto &child = tree.fNodes[childIdx];

      if (curCol == 0) {
         PrintIndent(stream, indent);
      }

      // Colors
      const bool isDir = ClassInheritsFrom(child.fClassName.c_str(), "TDirectory");
      if (isTerminal) {
         if (isDir)
            stream << Color(kAnsiBlue);
         else if (ClassInheritsFrom(child.fClassName.c_str(), "TTree"))
            stream << Color(kAnsiGreen);
      }

      // Handle line breaks. Lines are broken in the following situations:
      // - when the current column number reaches the max number of columns
      // - when we are in recursive mode and the item is a directory with children
      // - when we are in recursive mode and the NEXT item is a directory with children

      const bool isDirWithRecursiveDisplay = isDir && (flags & RootLsArgs::kRecursiveListing) && child.fNChildren > 0;

      bool nextIsDirWithRecursiveDisplay = false;
      if ((flags & RootLsArgs::kRecursiveListing) && i < nNodes - 1) {
         NodeIdx_t nextChildIdx = uniqueNodes[i + 1];
         const auto &nextChild = tree.fNodes[nextChildIdx];
         nextIsDirWithRecursiveDisplay =
            nextChild.fNChildren > 0 && ClassInheritsFrom(nextChild.fClassName.c_str(), "TDirectory");
      }

      const bool isExtremal = (((curCol + 1) % nCols) == 0) || (i == nNodes - 1) || isDirWithRecursiveDisplay ||
                              nextIsDirWithRecursiveDisplay;
      auto nodeName = child.fName + (displayAllCycles ? ";" + std::to_string(child.fCycle) : "");
      if (!isExtremal) {
         stream << std::left << std::setw(colWidths[curCol % nCols]) << nodeName;
      } else {
         stream << std::setw(1) << nodeName;
      }
      stream << Color(kAnsiNone);

      if (isExtremal) {
         stream << '\n';
         curCol = 0;
      } else {
         ++curCol;
      }

      if (isDirWithRecursiveDisplay) {
         PrintChildrenInColumns(stream, tree, childIdx, flags, indent + 2);
      }
   }
}

// Prints all children of `nodeIdx`-th node in a ls-like fashion.
static void PrintChildrenInColumns(std::ostream &stream, const RootObjTree &tree, NodeIdx_t nodeIdx,
                                   std::uint32_t flags, Indent indent)
{
   const auto &node = tree.fNodes[nodeIdx];
   if (node.fNChildren == 0)
      return;

   std::vector<NodeIdx_t> children(node.fNChildren);
   std::iota(children.begin(), children.end(), node.fFirstChild);
   PrintNodesInColumns(stream, tree, children.begin(), children.end(), flags, indent);
}

// Main entrypoint of the program
static void RootLs(const RootLsArgs &args, std::ostream &stream = std::cout)
{
   const Indent outerIndent = (args.fSources.size() > 1) * 2;
   for (const auto &source : args.fSources) {
      if (args.fSources.size() > 1) {
         stream << source.fFileName << " :\n";
      }

      if (args.fFlags & (RootLsArgs::kLongListing | RootLsArgs::kTreeListing | RootLsArgs::kRNTupleListing))
         PrintNodesDetailed(stream, source.fObjectTree, source.fObjectTree.fLeafList.begin(),
                            source.fObjectTree.fLeafList.end(), args.fFlags, outerIndent);
      else
         PrintNodesInColumns(stream, source.fObjectTree, source.fObjectTree.fLeafList.begin(),
                             source.fObjectTree.fLeafList.end(), args.fFlags, outerIndent);

      const bool manySources = source.fObjectTree.fDirList.size() + source.fObjectTree.fLeafList.size() > 1;
      const Indent indent = outerIndent + manySources * 2;
      for (NodeIdx_t rootIdx : source.fObjectTree.fDirList) {
         if (manySources) {
            PrintIndent(stream, outerIndent);
            stream << NodeFullPath(source.fObjectTree, rootIdx, ENodeFullPathOpt::kExcludeFilename) << " :\n";
         }

         if (args.fFlags & (RootLsArgs::kLongListing | RootLsArgs::kTreeListing | RootLsArgs::kRNTupleListing))
            PrintChildrenDetailed(stream, source.fObjectTree, rootIdx, args.fFlags, indent);
         else
            PrintChildrenInColumns(stream, source.fObjectTree, rootIdx, args.fFlags, indent);
      }
   }
}

static RootLsArgs ParseArgs(const char **args, int nArgs)
{
   using FT = ROOT::RCmdLineOpts::EFlagType;

   RootLsArgs outArgs;
   ROOT::RCmdLineOpts opts;
   opts.AddFlag({"-h", "--help"}, FT::kSwitch, "show this help message and exit");
   opts.AddFlag({"-1", "--oneColumn"}, FT::kSwitch, "Print content in one column");
   opts.AddFlag({"-l", "--longListing"}, FT::kSwitch, "Use a long listing format");
   opts.AddFlag({"-t", "--treeListing"}, FT::kSwitch, "List tree entries and branches recursively in long format");
   opts.AddFlag({"-R", "--rntupleListing"}, FT::kSwitch, "Print RNTuples recursively and use a long listing format.");
   opts.AddFlag({"-r", "--recursiveListing"}, FT::kSwitch, "Traverse file recursively entering any TDirectory");
   opts.AddFlag({"-c", "--allCycles"}, FT::kSwitch, "Force display of all objects' cycles");

   opts.Parse(args, nArgs);
   for (const auto &err : opts.GetErrors())
      Err() << err << "\n";

   ROOT::RCmdLineOpts::RMakeHelpOptions helpOpts;
   helpOpts.fDescription = kDescription;
   helpOpts.fWrapDescription = false;
   helpOpts.fPositionalArgs = "FILE [FILE...]";

   if (opts.GetSwitch("help")) {
      outArgs.fHelp = opts.MakeLongHelp(Detail::gLogName, helpOpts);
      return outArgs;
   }

   if (!opts.GetErrors().empty() || opts.GetArgs().empty()) {
      outArgs.fHelp = opts.MakeShortHelp(Detail::gLogName, helpOpts);
      return outArgs;
   }

   outArgs.fFlags |= opts.GetSwitch("oneColumn") * RootLsArgs::kOneColumn;
   outArgs.fFlags |= opts.GetSwitch("longListing") * RootLsArgs::kLongListing;
   outArgs.fFlags |= opts.GetSwitch("treeListing") * RootLsArgs::kTreeListing;
   outArgs.fFlags |= opts.GetSwitch("recursiveListing") * RootLsArgs::kRecursiveListing;
   outArgs.fFlags |= opts.GetSwitch("rntupleListing") * RootLsArgs::kRNTupleListing;
   outArgs.fFlags |= opts.GetSwitch("allCycles") * RootLsArgs::kForceAllCycles;

   // Positional arguments
   auto flags = !!(outArgs.fFlags & RootLsArgs::kRecursiveListing) * EGetMatchingPathsFlags::kRecursive;
   outArgs.fSources = ROOT::CmdLine::ParseRootSources(opts.GetArgs(), flags);

   return outArgs;
}

int main(int argc, char **argv)
{
   // Ignore diagnostics up to (but excluding) kError to avoid spamming users with TClass::Init warnings.
   gErrorIgnoreLevel = kError;

   InitLog("rootls");

   auto args = ParseArgs(const_cast<const char **>(argv) + 1, argc - 1);
   if (!args.fHelp.empty()) {
      std::cerr << args.fHelp << "\n";
      return 1;
   }

   // sort sources by name
   std::sort(args.fSources.begin(), args.fSources.end(),
             [](const auto &a, const auto &b) { return a.fFileName < b.fFileName; });

   // sort leaves by namecycle
   bool errors = false;
   for (auto &source : args.fSources) {
      if (!source.fErrors.empty()) {
         errors = true;
         for (const auto &err : source.fErrors)
            Err() << err << "\n";
      }
      std::sort(source.fObjectTree.fLeafList.begin(), source.fObjectTree.fLeafList.end(),
                [&tree = source.fObjectTree](NodeIdx_t aIdx, NodeIdx_t bIdx) {
                   const auto &a = tree.fNodes[aIdx];
                   const auto &b = tree.fNodes[bIdx];
                   // Note that we order by decreasing cycle, i.e. from most to least recent
                   return (a.fName != b.fName) ? a.fName < b.fName : a.fCycle > b.fCycle;
                });
   }

   RootLs(args);

   return errors;
}
