# include() this after idf_component_register() in every Zang component: strict warnings on OUR code only.
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra -Wshadow -Wno-unused-parameter
                       $<$<COMPILE_LANGUAGE:C>:-Werror=implicit-function-declaration>
                       $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>)
