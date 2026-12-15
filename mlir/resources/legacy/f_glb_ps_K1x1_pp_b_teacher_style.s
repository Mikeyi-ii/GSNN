L.f_glb_ps_K1x1_pp_b_be:
        st $r1,$r0,0 
        copyi $r7,0
        copyi $r6,0
        st $r6,$r0,6
L.7835211_forinit_:
        copyi $r5,0 
L.7835211_forbegin_:
        st $r5,$r0,2
        wait eq,$g2
        ld $r6,$r0,6
L.7823101_forinit_:
        copyi $g7,0 
L.7823101_forbegin_:
        ld $base1,$r2,3
        ld $r3,$r2,0
L.782111_forinit_:
        copyi $r4,0 
L.782111_forbegin_:
        st $r4,$r0,3
        ld $r6,$r0,6
        subi $r0,$r0,4 
        st $r3,$r0,3 
        st $r6,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_even_16_1x1_be 
        addi $r0,$r0,4 
        ld $r4,$r0,3
        addi $r4,$r4,15
        ld $r3,$r2,0
L.782111_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.782111_forbegin_
L.7823101_forend_:
        addi $g7,$g7,1 
        copyi $r1,8 
        sub $r1,$r1,$g7 
        ja gt,$r1,L.7823101_forbegin_
        ld $r6,$r0,6
        addi $r6,$r6,16
        st $r6,$r0,6
        copyi $g2,1
        wait eq,$g3
        ld $r6,$r0,6
L.7823201_forinit_:
        copyi $g7,0 
L.7823201_forbegin_:
        ld $base1,$r2,3
        ld $r3,$r2,0
L.782121_forinit_:
        copyi $r4,0 
L.782121_forbegin_:
        st $r4,$r0,3
        ld $r6,$r0,6
        subi $r0,$r0,4 
        st $r3,$r0,3 
        st $r6,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_odd_16_1x1_be 
        addi $r0,$r0,4 
        ld $r4,$r0,3
        addi $r4,$r4,15
        ld $r3,$r2,0
L.782121_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.782121_forbegin_
L.7823201_forend_:
        addi $g7,$g7,1 
        copyi $r1,8 
        sub $r1,$r1,$g7 
        ja gt,$r1,L.7823201_forbegin_
        ld $r6,$r0,6
        addi $r6,$r6,16
        st $r6,$r0,6
        copyi $g3,1
        ld $r5,$r0,2
        addi $r5,$r5,15
        ld $r3,$r2,1
L.7835211_forend_:
        addi $r5,$r5,1 
        copy $r1,$r3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.7835211_forbegin_
L.f_glb_ps_K1x1_pp_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_even_16_1x1_be:
        st $r1,$r0,0 
L.788611_ifbegin_:
        #subi $r4,$r4,0 
        ja ne,$r4,L.788611_then_ 
        ja always,$r0,L.788611_else_ 
L.788611_then_:
        ld $base2,$r2,6
        ld $base0,$r2,8
        ld $incr2,$r2,10
        ja always,$r0,L.788611_ifend_ 
L.788611_else_:
        ld $base2,$r2,9
        ld $base0,$r2,8
        copyi $incr2,0
        ld $r6,$r0,2
        add $base2,$base2,$r6
L.788611_ifend_:
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_1x1_glb_s1_ps_b_be 
        addi $r0,$r0,11 
        ld $incr2,$r2,10
        ld $base2,$r2,8
        ld $base0,$r2,6
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_1x1_glb_s1_ps_b_be 
        addi $r0,$r0,11 
L.f_even_16_1x1_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_odd_16_1x1_be:
        st $r1,$r0,0 
L.788621_ifbegin_:
        ja ne,$r4,L.788621_then_ 
        ja always,$r0,L.788621_else_ 
L.788621_then_:
        ld $base2,$r2,7
        ld $base0,$r2,8
        ld $incr2,$r2,10
        ja always,$r0,L.788621_ifend_ 
L.788621_else_:
        ld $base2,$r2,9
        ld $base0,$r2,8
        copyi $incr2,0
        ld $r6,$r0,2
        add $base2,$base2,$r6
L.788621_ifend_:
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_1x1_glb_s1_ps_b_be 
        addi $r0,$r0,11 
        ld $incr2,$r2,10
        ld $base2,$r2,8
        ld $base0,$r2,7
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_1x1_glb_s1_ps_b_be 
        addi $r0,$r0,11 
L.f_odd_16_1x1_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_1x1_glb_s1_ps_b_be:
        st $r1,$r0,0 
        st $r6,$r0,8
        ld $base1,$r0,1
        st $base1,$r0,9
        ld $base1,$r2,2
        add $base1,$base1,$r7
        #copyi $incr1,0
        #copyi $ctr,1
        #filteri wt3,7,inactive
        #copyi $ctr,0
        #filteri wt3,6,inactive
        filteri once,wt9,0x1fe,inactive
        addi $r7,$r7,2
        ld $base1,$r0,9
        ld $base0,$r0,2
        ld $base2,$r0,3
        shli $r3,$g7,18
        add $base0,$base0,$r3
        st $base0,$r0,10
        add $base2,$base2,$r3
        st $base2,$r0,6
        ld $incr1,$r2,5
        copyi $r4,0
        st $r4,$r0,7
        ld $r3,$r2,5
        shri $r3,$r3,3
L.788171_forinit_:
        copy $r6,$r3 
L.788171_forbegin_:
        ld $base1,$r0,9
        ld $base0,$r0,10
        ld $base2,$r0,6
        #ld $r3,$r2,5
        #sub $base1,$base1,$r3
        #sub $base1,$base1,$r3
        ld $incr2,$r0,4
        #copyi $incr0,0
        ld $r4,$r0,7
        add $base0,$base0,$r4
        #ld $incr2,$r0,4
L.78110_ifbegin_:
        #subi $incr2,$incr2,0 
        ja eq,$incr2,L.78110_then_ 
        ja always,$r0,L.78110_else_ 
L.78110_then_:
        ja always,$r0,L.78110_ifend_ 
L.78110_else_:
        add $base2,$base2,$r4
L.78110_ifend_:
        add $base1,$base1,$r4
        copyi $ctr,1
        filteri in6,0,inactive
        ld $incr0,$r2,10
        ld $incr2,$r0,4
        ld $r3,$r2,5
        #shri $r3,$r3,1
        #copy $ctr,$r3
        shri $ctr,$r3,1
        subi $ctr,$ctr,1
        filteri in6,0,x1,partial,global
        #ld $incr1,$r2,5
        #ld $incr0,$r2,10
        #ld $incr2,$r0,4
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr0
	#add $base2,$base2,$incr2
        addi $r4,$r4,8
        st $r4,$r0,7
L.788171_forend_:
        subi $r6,$r6,1 
        ja ne,$r6,L.788171_forbegin_
        ld $r3,$r2,5
        #shri $r3,$r3,1
        #subi $r3,$r3,4
        muli $r3,$r3,3
	addi $base1,$base1,8
        sub $base1,$base1,$r3
        #subi $r3,$r3,8
        #sub $base1,$base1,$r3
        st $base1,$r0,9
L.f_1x1_glb_s1_ps_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
