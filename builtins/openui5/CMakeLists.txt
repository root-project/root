set(OPENUI5_VERSION "1.152.0")
set(OPENUI5_HASH "4882023d4760ed4c20602e36dd183b02a538fc7e8bbfda607b6e25bd1cbbcdb1")

ExternalProject_Add(
    BUILTIN_OPENUI5
    DOWNLOAD_DIR ${ROOT_DOWNLOAD_DIR}
    URL ${lcgpackages}/openui5-runtime-${OPENUI5_VERSION}.zip
        https://github.com/UI5/openui5/releases/download/${OPENUI5_VERSION}/openui5-runtime-${OPENUI5_VERSION}.zip
    URL_HASH SHA256=${OPENUI5_HASH}
    CONFIGURE_COMMAND ""
    # Keep only the parts of the runtime that ROOT uses
    BUILD_COMMAND ${CMAKE_COMMAND} -DOPENUI5_DIR=<SOURCE_DIR> -P ${CMAKE_CURRENT_SOURCE_DIR}/TrimOpenUI5.cmake
    INSTALL_COMMAND ""
    SOURCE_DIR ${CMAKE_BINARY_DIR}/ui5/distribution
    TIMEOUT 600
)

install(DIRECTORY ${CMAKE_BINARY_DIR}/ui5/distribution/ DESTINATION ${CMAKE_INSTALL_OPENUI5DIR}/distribution/ COMPONENT libraries ${DIR_PERMISSIONS})

# Check that the openui5 modules and libraries used by ROOT's web GUIs and
# JSROOT are present in the trimmed runtime
if(testing)
  # JSROOT is only in the build tree with builtin_jsroot; otherwise it is
  # loaded from the web at runtime and only ROOT's own ui5 sources are checked
  set(jsroot_arg)
  if(builtin_jsroot)
    set(jsroot_arg -DJSROOT_DIR=${CMAKE_BINARY_DIR}/js/modules)
  endif()
  ROOT_ADD_TEST(test-openui5-references
    COMMAND ${CMAKE_COMMAND}
            -DOPENUI5_DIR=${CMAKE_BINARY_DIR}/ui5/distribution
            -DUI5_DIR=${CMAKE_SOURCE_DIR}/ui5
            ${jsroot_arg}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckOpenUI5.cmake)
endif()

set_property(GLOBAL APPEND PROPERTY ROOT_EXTERNAL_PROJECTS BUILTIN_OPENUI5)
