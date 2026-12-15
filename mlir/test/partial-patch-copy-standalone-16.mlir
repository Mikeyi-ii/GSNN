module {
  func.func @standalone_patch_copy_16(%src: tensor<1x16x16x16xf32>) -> tensor<1x16x8x8xf32> {
    %patch = gsnnisa.patch_copy %src {
      gsnn.address = 2097152 : i64,
      gsnn.size_bytes = 2048 : i64,
      gsnn.slot_bytes = 2048 : i64,
      gsnn.copy_source_address = 1048576 : i64,
      gsnn.copy_source_row_bytes = 32 : i64,
      gsnn.copy_source_plane_bytes = 512 : i64,
      gsnn.copy_x = 8 : i64,
      gsnn.copy_y = 4 : i64,
      gsnn.patch_copy_required
    } : tensor<1x16x16x16xf32> -> tensor<1x16x8x8xf32>
    return %patch : tensor<1x16x8x8xf32>
  }
}