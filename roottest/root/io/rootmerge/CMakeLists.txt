# NOTE: this test suite was copypasted from the rootmerge one, with the due adaptations in option syntax.

if(pyroot)
  ROOT_ADD_PYUNITTEST(input_validation input_validation.py GENERIC PYTHON_DEPS pytest)
endif()


################################################################
#                    compression tests                         #
################################################################
if(pyroot)
  ROOT_ADD_PYUNITTEST(compression_settings test_compression_settings.py GENERIC PYTHON_DEPS pytest)
endif()

set(DIR "${CMAKE_CURRENT_SOURCE_DIR}")

# merge 2 RNTuples passing an explicit compression
ROOTTEST_ADD_TEST(test_rootmerge_MergeChangeComp_explicit
                  PRECMD ${ROOT_root_CMD} -q -b "${DIR}/merge_gen_input_tuples.C(\"test_comp_in1.root\", \"test_comp_in2.root\")"
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 404 test_comp_out.root test_comp_in1.root test_comp_in2.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/merge_changeComp_check_output.C(404, 404, \"test_comp_out.root\", \"test_comp_in1.root\", \"test_comp_in2.root\")"
                  FIXTURES_SETUP root-io-rootmerge-test_MergeChangeComp_explicit-fixture
)

# merge 2 RNTuples without passing a compression
ROOTTEST_ADD_TEST(test_rootmerge_MergeChangeComp_default
                  FIXTURES_REQUIRED root-io-rootmerge-test_MergeChangeComp_explicit-fixture
                  PRECMD ${ROOT_root_CMD} -q -b "${DIR}/merge_gen_input_tuples.C(\"test_comp_in_def_1.root\", \"test_comp_in_def_2.root\")"
                  COMMAND ${ROOT_rootmerge_CMD} -f test_comp_out_def.root test_comp_in_def_1.root test_comp_in_def_2.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/merge_changeComp_check_output.C(505, 101, \"test_comp_out_def.root\", \"test_comp_in_def_1.root\", \"test_comp_in_def_2.root\")"
)

# merge 2 RNTuples using the first tuple's compression
# NOTE: merge_gen_input_tuples.C generates the first tuple as 505 and the second as 101
ROOTTEST_ADD_TEST(test_rootmerge_MergeChangeComp_first
                  FIXTURES_REQUIRED root-io-rootmerge-test_MergeChangeComp_explicit-fixture
                  PRECMD ${ROOT_root_CMD} -q -b "${DIR}/merge_gen_input_tuples.C(\"test_comp_in_ff_1.root\", \"test_comp_in_ff_2.root\")"
                  COMMAND ${ROOT_rootmerge_CMD} -f -c same test_comp_out_ff.root test_comp_in_ff_2.root test_comp_in_ff_1.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/merge_changeComp_check_output.C(101, 101, \"test_comp_out_ff.root\", \"test_comp_in_ff_1.root\", \"test_comp_in_ff_2.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_TreeChangeComp
                  PRECMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_gen_input_tree.C(\"test_comp_tree_in.root\")"
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 401 test_comp_tree_out.root test_comp_tree_in.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_check_comp_tree.C(\"test_comp_tree_out.root\", \"test_comp_tree_in.root\", 401)"
)

################################################################
#                 miscellaneous tests                          #
################################################################

ROOTTEST_ADD_TEST(test_rootmerge_MergeNestedSameName
                  COMMAND ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_check_nested_same_name.C"
                  OUTREF rootmerge_check_nested_same_name.ref
)

ROOTTEST_ADD_TEST(test_rootmerge_MergeCMSOpenDataRNTuples
                  COMMAND ${ROOT_rootmerge_CMD} -f cms_opendata_merged.root ${CMAKE_CURRENT_SOURCE_DIR}/cms_opendata_0_100.root ${CMAKE_CURRENT_SOURCE_DIR}/cms_opendata_100_200.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_check_cms.C(\"cms_opendata_merged.root\", \"${CMAKE_CURRENT_SOURCE_DIR}/cms_opendata_0_200.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_MergeFilterBlacklist
                  PRECMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_gen_input_files.C(\"rootmerge_input\")"
                  COMMAND ${ROOT_rootmerge_CMD} -L ${DIR}/rootmerge_filter.txt --Ltype SkipListed -f filtered_blacklist.root rootmerge_input0.root rootmerge_input1.root rootmerge_input2.root rootmerge_input3.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_check_filtered.C(\"filtered_blacklist.root\", \"blacklist\")"
                  FIXTURES_SETUP root-io-rootmerge-test_MergeFilterBlacklist-fixture
)

ROOTTEST_ADD_TEST(test_rootmerge_MergeFilterWhitelist
                  FIXTURES_REQUIRED root-io-rootmerge-test_MergeFilterBlacklist-fixture
                  COMMAND ${ROOT_rootmerge_CMD} -L ${DIR}/rootmerge_filter.txt --Ltype OnlyListed -f filtered_whitelist.root rootmerge_input0.root rootmerge_input1.root rootmerge_input2.root rootmerge_input3.root
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_check_filtered.C(\"filtered_whitelist.root\", \"whitelist\")"
)

################################################################
#                 argument parsing tests                       #
################################################################
ROOTTEST_ADD_TEST(test_rootmerge_args_missing_output
                  COMMAND ${ROOT_rootmerge_CMD}
                  PASSREGEX "Error in <rootmerge>: missing output file."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_missing_input
                  COMMAND ${ROOT_rootmerge_CMD} foo.root
                  PASSREGEX "Error in <rootmerge>: missing input file."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_gen_input
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_in.root
                  COMMAND ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_gen_input_tree.C(\"rootmerge_args_in.root\")"
                  FIXTURES_SETUP root-io-rootmerge-test_rootmerge_args_gen_input-fixture
)

ROOTTEST_ADD_TEST(test_rootmerge_args_help_short
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  COMMAND ${ROOT_rootmerge_CMD} -n 0 rootmerge_args_n0_out.root rootmerge_args_in.root -h
                  PASSREGEX "usage: rootmerge"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_help_long
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  COMMAND ${ROOT_rootmerge_CMD} -n 0 rootmerge_args_n0_out.root rootmerge_args_in.root -help
                  PASSREGEX "usage: rootmerge"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_help_long2
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  COMMAND ${ROOT_rootmerge_CMD} -n 0 rootmerge_args_n0_out.root rootmerge_args_in.root --help
                  PASSREGEX "usage: rootmerge"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_n0
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_n0_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -n 0 rootmerge_args_n0_out.root rootmerge_args_in.root
                  OUTREF rootmerge_args_n0.ref
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"rootmerge_args_n0_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_na
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_na_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -na rootmerge_args_na_out.root rootmerge_args_in.root
                  PASSREGEX "Error in <rootmerge>: Missing argument for flag -n"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_n_1
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_n_1_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -n 1 rootmerge_args_n_1_out.root rootmerge_args_in.root
                  OUTREF rootmerge_args_n_1.ref
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"rootmerge_args_n_1_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_jfa
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_jfa_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -jfa rootmerge_args_jfa_out.root rootmerge_args_in.root
                  PASSREGEX "Error in <rootmerge>: Missing argument for flag -j"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_j_10a
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_j_10a_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -j 10a rootmerge_args_j_10a_out.root rootmerge_args_in.root
                  PASSREGEX "Error in <rootmerge>: Failed to parse flag `jobs` with value `10a` as an integer."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_j
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_j_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -j rootmerge_args_j_out.root rootmerge_args_in.root
                  PASSREGEX "Error in <rootmerge>: Failed to parse flag `jobs` with value `rootmerge_args_j_out.root` as an integer."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_j0
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_j0_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -j 0 rootmerge_args_j0_out.root rootmerge_args_in.root
                  PASSRC 0
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"rootmerge_args_j0_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_ff_j_2
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_ff_j_2_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -c same rootmerge_args_ff_j_2_out.root rootmerge_args_in.root rootmerge_args_in.root -j 2
                  OUTREF rootmerge_args_ff_j_2.ref
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"rootmerge_args_ff_j_2_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_minusminus
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f -- --rootmerge_args_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 0 -- --rootmerge_args_out.root rootmerge_args_in.root
                  OUTREF rootmerge_args_minusminus.ref
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"--rootmerge_args_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_minusminus2
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f -- --rootmerge_args2_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -f --rootmerge_args2_out.root -- rootmerge_args_in.root
                  PASSREGEX "Unknown flag: --rootmerge_args2_out.root"
                  # File should not exist
                  PASSRC 2
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"--rootmerge_args2_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_multiple_pos
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_multiple_pos_out.root
                  # Mixing flags and positional arguments is unsupported in hadd but supported in rootmerge
                  COMMAND ${ROOT_rootmerge_CMD} -f -c same rootmerge_args_multiple_pos_out.root -k rootmerge_args_in.root
                  PASSRC 0
)

ROOTTEST_ADD_TEST(test_rootmerge_args_cachesize
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_cachesize_out.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_cachesize_out.root rootmerge_args_in.root --cachesize 100M -f
                  OUTREF rootmerge_args_cachesize.ref
                  POSTCMD ${ROOT_root_CMD} -q -b "${DIR}/rootmerge_args_verify.C(\"rootmerge_args_cachesize_out.root\")"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_missing_arg
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_missing_arg_out.root
                  COMMAND ${ROOT_rootmerge_CMD} -n rootmerge_args_missing_arg_out.root rootmerge_args_in.root
                  PASSREGEX "Error in <rootmerge>: Failed to parse flag `max-files` with value `rootmerge_args_missing_arg_out.root` as an integer."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_missing_arg2
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_missing_arg2_out.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_missing_arg2_out.root rootmerge_args_in.root -n
                  PASSREGEX "Error in <rootmerge>: Missing argument for flag -n"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_wrong_ltype
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_wrong_ltype.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_wrong_ltype.root rootmerge_args_in.root -L foo --Ltype onlylisted
                  PASSREGEX "Error in <rootmerge>: invalid value for --list-type: onlylisted."
)

ROOTTEST_ADD_TEST(test_rootmerge_args_missing_ltype
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_missing_ltype.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_missing_ltype.root rootmerge_args_in.root -L foo
                  PASSREGEX "Error in <rootmerge>: -L must always be passed along with --Ltype"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_missing_l
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_missing_l.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_missing_l.root rootmerge_args_in.root --Ltype SkipListed
                  PASSREGEX "Error in <rootmerge>: -L must always be passed along with --Ltype"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_iofeature_missing
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_iofeature_missing.root
                  COMMAND ${ROOT_rootmerge_CMD} rootmerge_args_iofeature_missing.root rootmerge_args_in.root --experimental-io-features ThisFeatureDoesNotExist
                  PASSREGEX "Warning in <rootmerge>: failed to set IO feature 'ThisFeatureDoesNotExist'"
)

ROOTTEST_ADD_TEST(test_rootmerge_args_quiet
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_quiet.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 0 rootmerge_args_quiet.root rootmerge_args_in.root -vv
                  OUTREF rootmerge_args_quiet.ref
)

ROOTTEST_ADD_TEST(test_rootmerge_args_quieter
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_quieter.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 0 rootmerge_args_quieter.root rootmerge_args_in.root -v
                  OUTREF rootmerge_args_quieter.ref
)

ROOTTEST_ADD_TEST(test_rootmerge_args_quietest
                  FIXTURES_REQUIRED root-io-rootmerge-test_rootmerge_args_gen_input-fixture
                  PRECMD ${CMAKE_COMMAND} -E rm -f rootmerge_args_quietest.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -c 0 rootmerge_args_quietest.root rootmerge_args_in.root -q
                  OUTREF rootmerge_args_quietest.ref
)

################################################################
#                 regression tests                             #
################################################################
configure_file(file1_20706.root . COPYONLY)
configure_file(file2_20706.root . COPYONLY)
configure_file(filelist_20872.txt . COPYONLY)

ROOTTEST_ADD_TEST(test_rootmerge_regr_20706
                  PRECMD ${CMAKE_COMMAND} -E rm -f merged_20706.root
                  COMMAND ${ROOT_rootmerge_CMD} -f merged_20706.root file1_20706.root file2_20706.root
)

if(xrootd AND NOT MSVC)
ROOTTEST_ADD_TEST(test_rootmerge_regr_20872
                  PRECMD ${CMAKE_COMMAND} -E rm -f merged_20872.root
                  COMMAND ${ROOT_rootmerge_CMD} -f merged_20872.root root://eospublic.cern.ch//eos/root-eos/h1/dstarmb.root
)

ROOTTEST_ADD_TEST(test_rootmerge_regr_20872_2
                  PRECMD ${CMAKE_COMMAND} -E rm -f merged_20872_2.root
                  COMMAND ${ROOT_rootmerge_CMD} -f root://eospublic.cern.ch//eos/root-eos/h1/dstarmb.root @filelist_20872.txt
                  PASSREGEX "\"root://eospublic.cern.ch//eos/root-eos/h1/dstarmb.root\" cannot be both the target and an input!"
)
endif()

# Verify that the rootmerge (or rather, the RNTupleMerger) is able to cope with RNTuples written before schema version
# 1.0.0.1 (meaning they have the wrong type name normalization)
configure_file(check_merge_rntuple_634.C . COPYONLY)
ROOTTEST_ADD_TEST(test_rootmerge_merge_rntuple_634,
                  PRECMD ${CMAKE_COMMAND} -E rm -f test_rootmerge_merge_rntuple_634_merged.root
                  COMMAND ${ROOT_rootmerge_CMD} -f test_rootmerge_merge_rntuple_634_merged.root ${DIR}/test_rootmerge_merge_rntuple_634_1.root ${DIR}/test_rootmerge_merge_rntuple_634_2.root
                  POSTCMD ${ROOT_root_CMD} -q check_merge_rntuple_634.C
                  PASSRC 0)


# Regression test for https://github.com/root-project/root/issues/23666.
# "test_rootmerge_nested_objects_23666.root" contains a TTree in a nested directory
# "A/B/tree" with one branch "x", and one entry where "x" is 42.
configure_file(test_rootmerge_nested_objects_23666.root . COPYONLY)
ROOTTEST_ADD_TEST(test_rootmerge_nested_objects_argn_23666,
                  PRECMD ${CMAKE_COMMAND} -E rm -f test_rootmerge_nested_objects_argn_23666_merged.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -n 3 test_rootmerge_nested_objects_argn_23666_merged.root ${DIR}/test_rootmerge_nested_objects_23666.root ${DIR}/test_rootmerge_nested_objects_23666.root ${DIR}/test_rootmerge_nested_objects_23666.root
                  POSTCMD ${ROOT_root_CMD} -q ${DIR}/rootmerge_check_nested_objects_argn_23666.C
                  PASSRC 0)

ROOTTEST_ADD_TEST(test_rootmerge_nested_objects_128files_23666,
                  PRECMD ${CMAKE_COMMAND} -E rm -f test_rootmerge_nested_objects_128files_23666_merged.root
                  COMMAND ${ROOT_rootmerge_CMD} -f test_rootmerge_nested_objects_128files_23666_merged.root @${DIR}/test_rootmerge_nested_objects_128files_23666.txt
                  POSTCMD ${ROOT_root_CMD} -q ${DIR}/rootmerge_check_nested_objects_128files_23666.C
                  PASSRC 0)
ROOTTEST_ADD_TEST(test_rootmerge_nested_objects_128files_n16_23666,
                  PRECMD ${CMAKE_COMMAND} -E rm -f test_rootmerge_nested_objects_128files_23666_merged.root
                  COMMAND ${ROOT_rootmerge_CMD} -f -n 16 test_rootmerge_nested_objects_128files_23666_merged.root @${DIR}/test_rootmerge_nested_objects_128files_23666.txt
                  POSTCMD ${ROOT_root_CMD} -q ${DIR}/rootmerge_check_nested_objects_128files_23666.C
                  PASSRC 0)
