# qwengine_image: image decoding and Qwen4 vision preprocessing (CPU only, CUDA-free).
add_library(qwengine_image STATIC
  image.cpp
  stb_image_impl.cpp
)
qwengine_internal_includes(qwengine_image)
target_include_directories(qwengine_image PUBLIC ${PROJECT_SOURCE_DIR}/src)
