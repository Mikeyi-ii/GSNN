module {
  func.func @standalone_patch_copy_24(%src: tensor<1x8x32x32xf32>) -> tensor<1x8x24x24xf32> {
    %patch = gsnnisa.patch_copy %src {
      gsnn.address = 3145728 : i64,
      gsnn.size_bytes = 9216 : i64,
      gsnn.slot_bytes = 9216 : i64,
      gsnn.copy_source_address = 1048576 : i64,
      gsnn.copy_source_row_bytes = 64 : i64,
      gsnn.copy_source_plane_bytes = 2048 : i64,
      gsnn.copy_x = 8 : i64,
      gsnn.copy_y = 4 : i64,
      gsnn.patch_copy_required
    } : tensor<1x8x32x32xf32> -> tensor<1x8x24x24xf32>
    return %patch : tensor<1x8x24x24xf32>
  }
}
