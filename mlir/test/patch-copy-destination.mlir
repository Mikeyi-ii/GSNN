module {
  func.func @patch_copy_destination(%src: tensor<1x8x8x16xf32>) -> tensor<1x8x8x16xf32> {
    %a = tensor.extract_slice %src[0, 0, 0, 0] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x16xf32> to tensor<1x8x8x8xf32>
    %b = tensor.extract_slice %src[0, 0, 0, 8] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x16xf32> to tensor<1x8x8x8xf32>
    %left = gsnnisa.patch_copy %a {
      gsnn.address = 2097152 : i64,
      gsnn.size_bytes = 2048 : i64,
      gsnn.slot_bytes = 2048 : i64,
      gsnn.copy_source_address = 1048576 : i64,
      gsnn.copy_source_row_bytes = 32 : i64,
      gsnn.copy_source_plane_bytes = 256 : i64,
      gsnn.copy_x = 0 : i64,
      gsnn.copy_y = 0 : i64,
      gsnn.copy_dest_offset_y = 0 : i64,
      gsnn.copy_dest_offset_x = 0 : i64,
      gsnn.copy_dest_row_bytes = 32 : i64,
      gsnn.copy_dest_plane_bytes = 256 : i64,
      gsnn.copy_core_h = 8 : i64,
      gsnn.copy_core_w = 8 : i64,
      gsnn.patch_copy_required
    } : tensor<1x8x8x8xf32> -> tensor<1x8x8x16xf32>
    %right = gsnnisa.patch_copy %b {
      gsnn.address = 2097152 : i64,
      gsnn.size_bytes = 2048 : i64,
      gsnn.slot_bytes = 2048 : i64,
      gsnn.copy_source_address = 1048576 : i64,
      gsnn.copy_source_row_bytes = 32 : i64,
      gsnn.copy_source_plane_bytes = 256 : i64,
      gsnn.copy_x = 8 : i64,
      gsnn.copy_y = 0 : i64,
      gsnn.copy_dest_offset_y = 0 : i64,
      gsnn.copy_dest_offset_x = 8 : i64,
      gsnn.copy_dest_row_bytes = 32 : i64,
      gsnn.copy_dest_plane_bytes = 256 : i64,
      gsnn.copy_core_h = 8 : i64,
      gsnn.copy_core_w = 8 : i64,
      gsnn.patch_copy_required
    } : tensor<1x8x8x8xf32> -> tensor<1x8x8x16xf32>
    return %right : tensor<1x8x8x16xf32>
  }
}