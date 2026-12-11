# Each component directory owns its CMakeLists.txt and defines the targets named here.
#   core     -> qwengine_core
#   kernels  -> qwengine_kernels (INTERFACE over qwengine_kernels_<area>)
#   io       -> qwengine_io
#   text     -> qwengine_text
#   model    -> qwengine_model
#   engine   -> qwengine_engine
#   serve    -> qwengine_serve
foreach(component core kernels io image text model engine serve)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${component}/CMakeLists.txt)
    add_subdirectory(${component})
  endif()
endforeach()
