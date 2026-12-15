L.f_input_wv_glb_1bank_d_w_K3x3_b_be:
        st $r1,$r0,0 
        ld $base1,$r2,9
        ld $base0,$r2,10
        ld $r3,$r2,8
        shri $r3,$r3,3
        subi $ctr,$r3,1
        subi $r0,$r0,6 
        st $r3,$r0,5 
        st $r3,$r0,4 
        st $base0,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputbias_conv14_2_be 
        addi $r0,$r0,6 
        ld $base1,$r2,3
        ld $base0,$r2,4
        ld $ctr,$r2,7
        subi $r0,$r0,5 
        st $r3,$r0,4 
        st $base0,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputslice_conv14_2_be 
        addi $r0,$r0,5 
        copyi $r7,0
L.810245_forinit_:
        copyi $r6,0 
L.810245_forbegin_:
        wait eq,$g1
        wait eq,$g0
        ld $base1,$r2,1
        add $base1,$base1,$r7
        ld $base0,$r2,2
        ld $ctr,$r2,6
        subi $r0,$r0,6 
        st $r3,$r0,5 
        st $r3,$r0,4 
        st $base0,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputweight_conv14_2_be 
        addi $r0,$r0,6 
        ld $r3,$r2,6
        addi $r3,$r3,1
        muli $r3,$r3,32
        add $r7,$r7,$r3
        copyi $g0,1
        wait eq,$g1
        ld $base1,$r2,1
        add $base1,$base1,$r7
        ld $base0,$r2,5
        ld $ctr,$r2,6
        subi $r0,$r0,6 
        st $r3,$r0,5 
        st $r3,$r0,4 
        st $base0,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputweight_conv14_2_be 
        addi $r0,$r0,6 
        ld $r3,$r2,6
        addi $r3,$r3,1
        muli $r3,$r3,32
        add $r7,$r7,$r3
        copyi $g1,1
        ld $r3,$r2,14
        add $r6,$r6,$r3
        ld $r3,$r2,8
L.810245_forend_:
        addi $r6,$r6,1 
        copy $r1,$r3 
        sub $r1,$r1,$r6 
        ja gt,$r1,L.810245_forbegin_
L.f_input_wv_glb_1bank_d_w_K3x3_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputweight_conv14_2_be:
        st $r1,$r0,0 
        st $r7,$r0,4
L.149627_forinit_:
        copyi $r7,0 
L.149627_forbegin_:
        st $base1,$r0,5
        ld $base0,$r0,3
        shli $r3,$r7,18
        add $base0,$base0,$r3
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,2
        inputi fp16,normal,1
        ld $base1,$r0,5
        ld $r3,$r2,0
        shli $r3,$r3,2
        ld $r5,$r2,8
        mul $r3,$r5,$r3
        add $base1,$base1,$r3
L.149627_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.149627_forbegin_
        ld $r7,$r0,4
L.f_inputweight_conv14_2_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputbias_conv14_2_be:
        st $r1,$r0,0 
        st $r7,$r0,4
L.130578_forinit_:
        copyi $r7,0 
L.130578_forbegin_:
        ld $base0,$r0,3
        shli $r3,$r7,18
        add $base0,$base0,$r3
        copyi $incr0,16
        copyi $incr1,16
        ld $ctr,$r0,2
        inputi fp16,normal,0
L.130578_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.130578_forbegin_
        ld $r7,$r0,4
L.f_inputbias_conv14_2_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputslice_conv14_2_be:
        st $r1,$r0,0 
        copyi $r4,0
L.139624_forinit_:
        copyi $r5,0 
L.139624_forbegin_:
L.139635_forinit_:
        copyi $r7,0 
L.139635_forbegin_:
        ld $base0,$r0,3
        shli $r3,$r7,18
        add $base0,$base0,$r3
        add $base0,$base0,$r4
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,2
        inputi fp16,normal,1
L.139635_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.139635_forbegin_
        ld $r3,$r2,12
        add $r4,$r4,$r3
        addi $r5,$r5,7
        ld $r3,$r2,0
L.139624_forend_:
        addi $r5,$r5,1 
        copy $r1,$r3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.139624_forbegin_
L.f_inputslice_conv14_2_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
