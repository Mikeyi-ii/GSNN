L.f_input_conv0_s1_d_ss_w_b_be:
        st $r1,$r0,0 
L.9607_forinit_:
        copyi $r5,0 
L.9607_forbegin_:
        ld $base1,$r2,9
        ld $base0,$r2,10
        ld $ctr,$r2,8
        subi $ctr,$ctr,1 
        subi $r0,$r0,5 
        st $r5,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputbias_conv0_be 
        addi $r0,$r0,5 
L.9607_forend_:
        addi $r5,$r5,1 
        copyi $r1,1 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.9607_forbegin_
        ld $base1,$r2,1
L.9610_forinit_:
        copyi $r5,0 
L.9610_forbegin_:
        ld $base0,$r2,2
        ld $ctr,$r2,6
        subi $r0,$r0,4 
        st $r5,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputweight_conv0_be 
        addi $r0,$r0,4 
L.9610_forend_:
        addi $r5,$r5,1 
        copyi $r1,3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.9610_forbegin_
        ld $base1,$r2,3
        wait eq,$g0
L.96112_forinit_:
        copyi $r5,0 
L.96112_forbegin_:
        ld $base0,$r2,4
        ld $ctr,$r2,7
        subi $r0,$r0,5 
        st $r5,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputdata_normal_be 
        addi $r0,$r0,5 
L.96112_forend_:
        addi $r5,$r5,1 
        copyi $r1,3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.96112_forbegin_
        copyi $g0,1
        ld $base1,$r2,3
        addi $base1,$base1,65024
        wait eq,$g0
L.9611_forinit_:
        copyi $r5,0 
L.9611_forbegin_:
        ld $base0,$r2,4
        ld $ctr,$r2,7
        subi $r0,$r0,5 
        st $r5,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_inputdata_normal_be 
        addi $r0,$r0,5 
L.9611_forend_:
        addi $r5,$r5,1 
        copyi $r1,3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.9611_forbegin_
        copyi $g0,1
L.f_input_conv0_s1_d_ss_w_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputdata_normal_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $base0,$r0,2
        ld $r7,$r0,4
        shli $r7,$r7,18
        add $base0,$base0,$r7
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,3
        inputi fp16,normal,1
        addi $base1,$base1,65024
L.f_inputdata_normal_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputbias_conv0_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $base0,$r0,2
        ld $r7,$r0,4
        shli $r7,$r7,18
        add $base0,$base0,$r7
        copyi $incr0,16
        copyi $incr1,16
        ld $ctr,$r0,3
        inputi fp16,normal,0
L.f_inputbias_conv0_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_inputweight_conv0_be:
        st $r1,$r0,0 
        ld $r7,$r0,3
        shli $r3,$r7,18
        add $base0,$base0,$r3
        ld $base1,$r0,1
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,2
        inputi fp16,normal,1
L.f_inputweight_conv0_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
