/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_StdClassNames
#define ROOT_StdClassNames

#include <set>
#include <string>

// Non-template classes of the C++ standard library (C++17, C++20, C++23),
// and the aliases and typedefs declared in namespace std, including those
// naming template instantiations (e.g. std::string, std::mt19937).
// rootcling warns if one of these is selected, since selecting it is not
// necessary. Names that do not exist for the standard or platform in use
// are harmless: they are only compared as strings.

namespace ROOT {
namespace Internal {

inline std::set<std::string> gUnsupportedClassesNormNames = {
   // =====================================================================
   // C++17
   // =====================================================================

   // ---- Classes ----

   // Exceptions
   "std::exception",
   "std::bad_exception",
   "std::nested_exception",
   "std::logic_error",
   "std::domain_error",
   "std::invalid_argument",
   "std::length_error",
   "std::out_of_range",
   "std::runtime_error",
   "std::range_error",
   "std::overflow_error",
   "std::underflow_error",
   "std::bad_alloc",
   "std::bad_array_new_length",
   "std::bad_cast",
   "std::bad_typeid",
   "std::bad_weak_ptr",
   "std::bad_function_call",
   "std::bad_optional_access",
   "std::bad_variant_access",
   "std::bad_any_cast",
   "std::system_error",
   "std::future_error",
   "std::regex_error",
   "std::filesystem::filesystem_error",

   // Types and utilities
   "std::type_info",
   "std::type_index",
   "std::any",
   "std::monostate",
   "std::error_category",
   "std::error_code",
   "std::error_condition",
   "std::to_chars_result",
   "std::from_chars_result",

   // Tag types
   "std::nothrow_t",
   "std::allocator_arg_t",
   "std::piecewise_construct_t",
   "std::in_place_t",
   "std::nullopt_t",
   "std::defer_lock_t",
   "std::try_to_lock_t",
   "std::adopt_lock_t",
   "std::input_iterator_tag",
   "std::output_iterator_tag",
   "std::forward_iterator_tag",
   "std::bidirectional_iterator_tag",
   "std::random_access_iterator_tag",

   // Concurrency
   "std::thread",
   "std::mutex",
   "std::recursive_mutex",
   "std::timed_mutex",
   "std::recursive_timed_mutex",
   "std::once_flag",
   "std::shared_mutex",
   "std::shared_timed_mutex",
   "std::condition_variable",
   "std::condition_variable_any",
   "std::atomic_flag",

   // I/O and locale
   "std::ios_base",
   "std::locale",
   "std::ctype_base",
   "std::codecvt_base",
   "std::time_base",
   "std::money_base",
   "std::messages_base",
   "std::strstreambuf",
   "std::istrstream",
   "std::ostrstream",
   "std::strstream",

   // Random numbers, numerics
   "std::random_device",
   "std::seed_seq",
   "std::bernoulli_distribution",
   "std::slice",
   "std::gslice",

   // std::chrono
   "std::chrono::system_clock",
   "std::chrono::steady_clock",
   "std::chrono::high_resolution_clock",

   // std::pmr
   "std::pmr::memory_resource",
   "std::pmr::synchronized_pool_resource",
   "std::pmr::unsynchronized_pool_resource",
   "std::pmr::monotonic_buffer_resource",
   "std::pmr::pool_options",

   // std::filesystem
   "std::filesystem::path",
   "std::filesystem::directory_entry",
   "std::filesystem::directory_iterator",
   "std::filesystem::recursive_directory_iterator",
   "std::filesystem::file_status",
   "std::filesystem::space_info",

   // std::execution
   "std::execution::sequenced_policy",
   "std::execution::parallel_policy",
   "std::execution::parallel_unsequenced_policy",

   // C library structs
   "std::div_t",
   "std::ldiv_t",
   "std::lldiv_t",
   "std::imaxdiv_t",
   "std::tm",
//   "std::timespec", Currently selected for the big PCM
   "std::lconv",

   // ---- Aliases of template instantiations ----

   // Strings
//   "std::string", Selected by ROOT itself
   "std::wstring",
   "std::u16string",
   "std::u32string",
   "std::string_view",
   "std::wstring_view",
   "std::u16string_view",
   "std::u32string_view",
   "std::pmr::string",
   "std::pmr::wstring",
   "std::pmr::u16string",
   "std::pmr::u32string",

   // Streams
   "std::streampos",
   "std::wstreampos",
   "std::u16streampos",
   "std::u32streampos",
   "std::ios",
   "std::wios",
   "std::streambuf",
   "std::wstreambuf",
   "std::istream",
   "std::wistream",
   "std::ostream",
   "std::wostream",
   "std::iostream",
   "std::wiostream",
   "std::stringbuf",
   "std::wstringbuf",
   "std::istringstream",
   "std::wistringstream",
   "std::ostringstream",
   "std::wostringstream",
   "std::stringstream",
   "std::wstringstream",
   "std::filebuf",
   "std::wfilebuf",
   "std::ifstream",
   "std::wifstream",
   "std::ofstream",
   "std::wofstream",
   "std::fstream",
   "std::wfstream",

   // <type_traits>
   "std::true_type",
   "std::false_type",

   // <ratio> (yocto, zepto, zetta and yotta exist only if intmax_t can represent them)
   "std::yocto",
   "std::zepto",
   "std::atto",
   "std::femto",
   "std::pico",
   "std::nano",
   "std::micro",
   "std::milli",
   "std::centi",
   "std::deci",
   "std::deca",
   "std::hecto",
   "std::kilo",
   "std::mega",
   "std::giga",
   "std::tera",
   "std::peta",
   "std::exa",
   "std::zetta",
   "std::yotta",

   // <chrono>
   "std::chrono::nanoseconds",
   "std::chrono::microseconds",
   "std::chrono::milliseconds",
   "std::chrono::seconds",
   "std::chrono::minutes",
   "std::chrono::hours",

   // <filesystem>
   "std::filesystem::file_time_type",

   // <regex>
   "std::regex",
   "std::wregex",
   "std::csub_match",
   "std::wcsub_match",
   "std::ssub_match",
   "std::wssub_match",
   "std::cmatch",
   "std::wcmatch",
   "std::smatch",
   "std::wsmatch",
   "std::cregex_iterator",
   "std::wcregex_iterator",
   "std::sregex_iterator",
   "std::wsregex_iterator",
   "std::cregex_token_iterator",
   "std::wcregex_token_iterator",
   "std::sregex_token_iterator",
   "std::wsregex_token_iterator",
   "std::pmr::cmatch",
   "std::pmr::wcmatch",
   "std::pmr::smatch",
   "std::pmr::wsmatch",

   // <random>
   "std::minstd_rand0",
   "std::minstd_rand",
   "std::mt19937",
   "std::mt19937_64",
   "std::ranlux24_base",
   "std::ranlux48_base",
   "std::ranlux24",
   "std::ranlux48",
   "std::knuth_b",
   "std::default_random_engine",

   // <atomic> (the exact-width ones exist only if the matching intN_t does)
   "std::atomic_bool",
   "std::atomic_char",
   "std::atomic_schar",
   "std::atomic_uchar",
   "std::atomic_short",
   "std::atomic_ushort",
   "std::atomic_int",
   "std::atomic_uint",
   "std::atomic_long",
   "std::atomic_ulong",
   "std::atomic_llong",
   "std::atomic_ullong",
   "std::atomic_char16_t",
   "std::atomic_char32_t",
   "std::atomic_wchar_t",
   "std::atomic_int8_t",
   "std::atomic_uint8_t",
   "std::atomic_int16_t",
   "std::atomic_uint16_t",
   "std::atomic_int32_t",
   "std::atomic_uint32_t",
   "std::atomic_int64_t",
   "std::atomic_uint64_t",
   "std::atomic_int_least8_t",
   "std::atomic_uint_least8_t",
   "std::atomic_int_least16_t",
   "std::atomic_uint_least16_t",
   "std::atomic_int_least32_t",
   "std::atomic_uint_least32_t",
   "std::atomic_int_least64_t",
   "std::atomic_uint_least64_t",
   "std::atomic_int_fast8_t",
   "std::atomic_uint_fast8_t",
   "std::atomic_int_fast16_t",
   "std::atomic_uint_fast16_t",
   "std::atomic_int_fast32_t",
   "std::atomic_uint_fast32_t",
   "std::atomic_int_fast64_t",
   "std::atomic_uint_fast64_t",
   "std::atomic_intptr_t",
   "std::atomic_uintptr_t",
   "std::atomic_size_t",
   "std::atomic_ptrdiff_t",
   "std::atomic_intmax_t",
   "std::atomic_uintmax_t",

   // ---- Aliases that don't name a template instantiation ----

   // <cstddef>
   "std::size_t",
   "std::ptrdiff_t",
   "std::nullptr_t",
   "std::max_align_t",

   // C library
   "std::FILE",
   "std::fpos_t",
   "std::clock_t",
   "std::time_t",
   "std::mbstate_t",
   "std::wint_t",
   "std::wctrans_t",
   "std::wctype_t",
   "std::sig_atomic_t",
   "std::jmp_buf",
   "std::va_list",
   "std::fenv_t",
   "std::fexcept_t",
   "std::float_t",
   "std::double_t",

   // C++ library
   "std::new_handler",
   "std::terminate_handler",
   "std::exception_ptr",
   "std::streamoff",
   "std::streamsize",
   "std::regex_constants::syntax_option_type",
   "std::regex_constants::match_flag_type",
   "std::regex_constants::error_type",

   // =====================================================================
   // Added in C++20
   // =====================================================================

   // ---- Classes ----
   "std::partial_ordering",
   "std::weak_ordering",
   "std::strong_ordering",
   "std::compare_three_way",
   "std::identity",
   "std::source_location",
   "std::format_error",
   "std::destroying_delete_t",
   "std::jthread",
   "std::stop_token",
   "std::stop_source",
   "std::nostopstate_t",
   "std::latch",
   "std::suspend_always",
   "std::suspend_never",
   "std::noop_coroutine_promise",
   "std::contiguous_iterator_tag",
   "std::default_sentinel_t",
   "std::unreachable_sentinel_t",
   "std::ranges::equal_to",
   "std::ranges::not_equal_to",
   "std::ranges::less",
   "std::ranges::greater",
   "std::ranges::less_equal",
   "std::ranges::greater_equal",
   "std::ranges::dangling",
   "std::ranges::view_base",
   "std::execution::unsequenced_policy",
   "std::chrono::utc_clock",
   "std::chrono::tai_clock",
   "std::chrono::gps_clock",
   "std::chrono::local_t",
   "std::chrono::day",
   "std::chrono::month",
   "std::chrono::year",
   "std::chrono::weekday",
   "std::chrono::weekday_indexed",
   "std::chrono::weekday_last",
   "std::chrono::month_day",
   "std::chrono::month_day_last",
   "std::chrono::month_weekday",
   "std::chrono::month_weekday_last",
   "std::chrono::year_month",
   "std::chrono::year_month_day",
   "std::chrono::year_month_day_last",
   "std::chrono::year_month_weekday",
   "std::chrono::year_month_weekday_last",
   "std::chrono::last_spec",
   "std::chrono::tzdb",
   "std::chrono::tzdb_list",
   "std::chrono::time_zone",
   "std::chrono::time_zone_link",
   "std::chrono::leap_second",
   "std::chrono::leap_second_info",
   "std::chrono::sys_info",
   "std::chrono::local_info",
   "std::chrono::nonexistent_local_time",
   "std::chrono::ambiguous_local_time",

   // ---- Aliases of template instantiations ----
   "std::u8string",
   "std::u8string_view",
   "std::pmr::u8string",
   "std::u8streampos",
   "std::syncbuf",
   "std::wsyncbuf",
   "std::osyncstream",
   "std::wosyncstream",
   "std::format_context",
   "std::wformat_context",
   "std::format_args",
   "std::wformat_args",
   "std::format_parse_context",
   "std::wformat_parse_context",
   "std::binary_semaphore",
   "std::noop_coroutine_handle",
   "std::atomic_char8_t",
   "std::atomic_signed_lock_free",
   "std::atomic_unsigned_lock_free",
   "std::chrono::days",
   "std::chrono::weeks",
   "std::chrono::months",
   "std::chrono::years",
   "std::chrono::sys_seconds",
   "std::chrono::sys_days",
   "std::chrono::local_seconds",
   "std::chrono::local_days",
   "std::chrono::utc_seconds",
   "std::chrono::tai_seconds",
   "std::chrono::gps_seconds",
   "std::chrono::zoned_seconds",

   // ---- Aliases that don't name a template instantiation ----
   "std::chrono::file_clock",

   // =====================================================================
   // Added in C++23
   // =====================================================================

   // ---- Classes ----
   "std::stacktrace_entry",
   "std::unexpect_t",
   "std::from_range_t",
   "std::sorted_unique_t",
   "std::sorted_equivalent_t",
   "std::layout_left",
   "std::layout_right",
   "std::layout_stride",

   // ---- Aliases of template instantiations ----
   "std::stacktrace",
   "std::pmr::stacktrace",
   "std::spanbuf",
   "std::wspanbuf",
   "std::ispanstream",
   "std::wispanstream",
   "std::ospanstream",
   "std::wospanstream",
   "std::spanstream",
   "std::wspanstream",

   // ---- Aliases that don't name a template instantiation ----
   // <stdfloat> (all optional)
   "std::float16_t",
   "std::float32_t",
   "std::float64_t",
   "std::float128_t",
   "std::bfloat16_t",

};

} // namespace Internal
} // namespace ROOT

#endif
