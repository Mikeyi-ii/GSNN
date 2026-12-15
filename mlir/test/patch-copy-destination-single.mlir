module {
  func.func @patch_copy_destination_single(%src: tensor<1x8x8x16xf32>) -> tensor<1x8x8x16xf32> {
    %full = tensor.extract_slice %src[0, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1]
      : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
    %out = gsnnisa.patch_copy %full {
      gsnn.address = 2097152 : i64,
      gsnn.size_bytes = 2048 : i64,
      gsnn.slot_bytes = 2048 : i64,
      gsnn.copy_source_address = 1048576 : i64,
      gsnn.copy_source_row_bytes = 32 : i64,
      gsnn.copy_source_plane_bytes = 256 : i64,
      gsnn.copy_x = 0 : i64,
      gsnn.copy_y = 0 : i64,
      gsnn.patch_copy_required
    } : tensor<1x8x8x16xf32> -> tensor<1x8x8x16xf32>
    return %out : tensor<1x8x8x16xf32>
  }
}