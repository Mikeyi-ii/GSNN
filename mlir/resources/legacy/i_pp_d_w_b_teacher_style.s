L.f_input_pp_d_w_b_be:
        st $r1,$r0,0 
        ld $base1,$r2,9
        ld $base0,$r2,10
        subi $r0,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadbias_be 
        addi $r0,$r0,4 
        ld $base1,$r2,1
        ld $base0,$r2,2
        ld $ctr,$r2,6
        subi $r0,$r0,4 
        st $base0,$r0,3 
        st $ctr,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadweight_be 
        addi $r0,$r0,4 
        ld $base1,$r2,3
        ld $base0,$r2,4
        ld $ctr,$r2,7
        subi $r0,$r0,4 
        st $ctr,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadslice_be 
        addi $r0,$r0,4 
L.f_input_pp_d_w_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_loadbias_be:
        st $r1,$r0,0 
L.71001_forinit_:
        copyi $r6,0 
L.71001_forbegin_:
L.71002_forinit_:
        copyi $r7,0 
L.71002_forbegin_:
        ld $base0,$r0,2
        shli $r3,$r7,18
        add $base0,$base0,$r3
        muli $r3,$r6,2
        add $base0,$base0,$r3
        copyi $ctr,0
        copyi $incr1,16
        copyi $incr0,16
        inputi fp16,normal,0
L.71002_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.71002_forbegin_
        addi $r6,$r6,7
        ld $r4,$r2,8
L.71001_forend_:
        addi $r6,$r6,1 
        copy $r1,$r4 
        sub $r1,$r1,$r6 
        ja gt,$r1,L.71001_forbegin_
L.f_loadbias_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_loadweight_be:
        st $r1,$r0,0 
L.5214943_forinit_:
        copyi $r7,0 
L.5214943_forbegin_:
        ld $base0,$r0,3
        shli $r3,$r7,18
        add $base0,$base0,$r3
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,2
        inputi fp16,normal,1
L.5214943_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.5214943_forbegin_
L.f_loadweight_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_loadslice_be:
        st $r1,$r0,0 
        copyi $r5,0
L.52171_forinit_:
        copyi $r7,0 
L.52171_forbegin_:
        ld $base1,$r0,1
        add $base1,$base1,$r5
        ld $base0,$r0,2
        shli $r3,$r7,18
        add $base0,$base0,$r3
L.52172_forinit_:
        copyi $r4,0 
L.52172_forbegin_:
        copyi $incr0,32
        copyi $incr1,32
        ld $ctr,$r0,3
        inputi fp16,normal,1
        ld $r3,$r2,12
        muli $r3,$r3,7
        add $base1,$base1,$r3
        ld $r3,$r2,0
        shri $r3,$r3,3
L.52172_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.52172_forbegin_
        ld $r3,$r2,12
        add $r5,$r5,$r3
L.52171_forend_:
        addi $r7,$r7,1 
        copyi $r1,8 
        sub $r1,$r1,$r7 
        ja gt,$r1,L.52171_forbegin_
L.f_loadslice_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
