L.f_input_pp_data_be:
        st $r1,$r0,0 
        ld $base1,$r2,3
        ld $base0,$r2,4
        ld $ctr,$r2,7
        subi $r0,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputslice_pool_be 
        addi $r0,$r0,4 
        copyi $g0,1
        copyi $g1,1
L.f_input_pp_data_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputslice_pool_be:
        st $r1,$r0,0 
L.1003_forinit_:
        copyi $r7,0 
L.1003_forbegin_:
        ld $base0,$r0,2
        shli $r3,$r7,18
        add $base0,$base0,$r3
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,3
        inputi fp16,normal,1
L.1003_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.1003_forbegin_
L.f_inputslice_pool_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
