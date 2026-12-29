# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

libmsl_compiler_files = files(
    'nir_to_msl.c',
    'msl_language_version.c',
    'msl_type_inference.c',
    'msl_iomap.c',
    'msl_nir_gather_common.c',
    'msl_nir_lower_common.c',
    'msl_nir_lower_input_attachments.c',
    'msl_nir_lower_nesting.c',
    'msl_nir_lower_subgroups.c',
    'msl_nir_opt_known_branches.c',
    'msl_sampler_minmax.c',
)

msl_nir_algebraic_c = custom_target(
  input : 'msl_nir_algebraic.py',
  output : 'msl_nir_algebraic.c',
  command : [
    prog_python, '@INPUT@', '-p', dir_compiler_nir,
  ],
  capture : true,
  depend_files : nir_algebraic_depends,
)


libmsl_compiler = static_library(
    'msl_compiler',
    [libmsl_compiler_files, msl_nir_algebraic_c],
    dependencies : [idep_nir, idep_mesautil, idep_vulkan_runtime],
    gnu_symbol_visibility: 'hidden',
    build_by_default: false,
)

idep_msl_to_nir = declare_dependency(
  link_with : libmsl_compiler,
)

if with_tests
  test(
    'msl_compiler_tests',
    executable(
      'msl_compiler_tests',
      files(
        'tests/language_version_tests.cpp',
        'tests/opt_known_branches_tests.cpp',
      ),
      gnu_symbol_visibility : 'hidden',
      dependencies : [idep_gtest, idep_nir, idep_mesautil],
      link_with : libmsl_compiler,
    ),
    suite : ['kosmickrisp'],
    protocol : 'gtest',
  )
endif
