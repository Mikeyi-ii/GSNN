L.f_output_main_conv0_s1_be:
        st $r1,$r0,0 
        wait eq,$g6
        subi $r0,$r0,2 
        copyi $r1,1 
        st $r1,$r0,1 
        calla $r1,L.f_output_main_top_be 
        addi $r0,$r0,2 
        subi $r0,$r0,2 
        copyi $r1,1 
        st $r1,$r0,1 
        calla $r1,L.f_output_main_bottom_be 
        addi $r0,$r0,2 
L.f_output_main_conv0_s1_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_output_main_top_be:
        st $r1,$r0,0 
        ld $base0,$r2,2
L.57_forinit_:
        copyi $r4,0 
L.57_forbegin_:
        st $r4,$r0,7
        wait ne,$g4
L.321_forinit_:
        copyi $r7,0 
L.321_forbegin_:
        ld $base1,$r2,0
        ld $ctr,$r2,4
        subi $r0,$r0,5 
        st $r7,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_kickout_top_be 
        addi $r0,$r0,5 
        ld $r3,$r2,3
L.321_forend_:
        addi $r7,$r7,1 
        copy $r1,$r3 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.321_forbegin_
        copyi $g4,0
        ld $r4,$r0,7
        addi $r4,$r4,7
        ld $r3,$r2,5
L.57_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.57_forbegin_
L.f_output_main_top_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_kickout_top_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $r7,$r0,4
        copyi $incr0,16
        copyi $incr1,16
        shli $r3,$r7,18
        add $base1,$base1,$r3
        ld $ctr,$r0,3
        outputi fp16
        addi $base0,$base0,16384
L.f_kickout_top_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_output_main_bottom_be:
        st $r1,$r0,0 
        ld $base0,$r2,2
L.5722_forinit_:
        copyi $r4,0 
L.5722_forbegin_:
        st $r4,$r0,7
        wait ne,$g4
L.32122_forinit_:
        copyi $r7,0 
L.32122_forbegin_:
        ld $base1,$r2,0
        ld $ctr,$r2,4
        subi $r0,$r0,5 
        st $r7,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_kickout_bottom_be 
        addi $r0,$r0,5 
        ld $r3,$r2,3
L.32122_forend_:
        addi $r7,$r7,1 
        copy $r1,$r3 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.32122_forbegin_
        copyi $g4,0
        ld $r4,$r0,7
        addi $r4,$r4,7
        ld $r3,$r2,5
L.5722_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.5722_forbegin_
L.f_output_main_bottom_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_kickout_bottom_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $r7,$r0,4
        addi $base0,$base0,16384
        copyi $incr0,16
        copyi $incr1,16
        shli $r3,$r7,18
        add $base1,$base1,$r3
        ld $ctr,$r0,3
        outputi fp16
L.f_kickout_bottom_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
