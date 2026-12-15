L.f_post_main_relu_pool_max_be:
        st $r1,$r0,0 
L.136_forinit_:
        copyi $r7,0 
L.136_forbegin_:
        ld $ctr,$r2,2
        subi $r0,$r0,3 
        st $ctr,$r0,1 
        calla $r1,L.f_post_with_max_relu_be 
        addi $r0,$r0,3 
        addi $r7,$r7,15
        ld $r3,$r2,6
L.136_forend_:
        addi $r7,$r7,1 
        copy $r1,$r3 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.136_forbegin_
L.f_post_main_relu_pool_max_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_post_with_max_relu_be:
        st $r1,$r0,0 
        wait eq,$g4
        wait ne,$g2
L.311_forinit_:
        copyi $r5,0 
L.311_forbegin_:
        ld $base1,$r2,0
        ld $base0,$r2,4
        shli $r3,$r5,18
        add $base1,$base1,$r3
        add $base0,$base0,$r3
        ld $ctr,$r0,1
        subi $r0,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_max_relu_be 
        addi $r0,$r0,4 
L.311_forend_:
        addi $r5,$r5,1 
        copyi $r1,8 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.311_forbegin_
        copyi $g4,1
        copyi $g2,0
        wait eq,$g5
        wait ne,$g3
L.312_forinit_:
        copyi $r5,0 
L.312_forbegin_:
        ld $base1,$r2,1
        ld $base0,$r2,5
        shli $r3,$r5,18
        add $base1,$base1,$r3
        add $base0,$base0,$r3
        ld $ctr,$r0,1
        subi $r0,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_max_relu_be 
        addi $r0,$r0,4 
L.312_forend_:
        addi $r5,$r5,1 
        copyi $r1,8 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.312_forbegin_
        copyi $g5,1
        copyi $g3,0
L.f_post_with_max_relu_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_max_relu_be:
        st $r1,$r0,0 
        copyi $r6,0
L.35311_forinit_:
        copyi $r4,0 
L.35311_forbegin_:
        ld $base1,$r0,1
        add $base1,$base1,$r6
        add $base1,$base1,$r6
        ld $base0,$r0,2
        add $base0,$base0,$r6
        ld $incr1,$r2,7
        muli $incr1,$incr1,2
        ld $incr0,$r2,8
        muli $incr0,$incr0,2
        ld $ctr,$r0,3
        posti r2,c2,rect
        addi $r6,$r6,8
        ld $r3,$r2,7
        shri $r3,$r3,3
L.35311_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.35311_forbegin_
L.f_max_relu_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
