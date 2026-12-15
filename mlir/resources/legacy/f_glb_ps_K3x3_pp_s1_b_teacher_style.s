L.f_glb_ps_K3x3_pp_s1_b_be:
        st $r1,$r0,0 
        copyi $r7,0
        copyi $r6,0
        st $r6,$r0,6
L.5235211_forinit_:
        copyi $r5,0 
L.5235211_forbegin_:
        st $r5,$r0,2
        wait eq,$g2
        ld $r6,$r0,6
L.5223101_forinit_:
        copyi $g7,0 
L.5223101_forbegin_:
        ld $base1,$r2,3
        ld $r3,$r2,0
L.522111_forinit_:
        copyi $r4,0 
L.522111_forbegin_:
        st $r4,$r0,3
        ld $r6,$r0,6
        subi $r0,$r0,4 
        st $r3,$r0,3 
        st $r6,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_even_16_3x3_s1_be 
        addi $r0,$r0,4 
        ld $r4,$r0,3
        addi $r4,$r4,15
        ld $r3,$r2,0
L.522111_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.522111_forbegin_
L.5223101_forend_:
        addi $g7,$g7,1 
        copyi $r1,8 
        sub $r1,$r1,$g7 
        ja gt,$r1,L.5223101_forbegin_
        ld $r6,$r0,6
        addi $r6,$r6,16
        st $r6,$r0,6
        copyi $g2,1
        wait eq,$g3
        ld $r6,$r0,6
L.5223201_forinit_:
        copyi $g7,0 
L.5223201_forbegin_:
        ld $base1,$r2,3
        ld $r3,$r2,0
L.522121_forinit_:
        copyi $r4,0 
L.522121_forbegin_:
        st $r4,$r0,3
        ld $r6,$r0,6
        subi $r0,$r0,4 
        st $r3,$r0,3 
        st $r6,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_odd_16_3x3_s1_be 
        addi $r0,$r0,4 
        ld $r4,$r0,3
        addi $r4,$r4,15
        ld $r3,$r2,0
L.522121_forend_:
        addi $r4,$r4,1 
        copy $r1,$r3 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.522121_forbegin_
L.5223201_forend_:
        addi $g7,$g7,1 
        copyi $r1,8 
        sub $r1,$r1,$g7 
        ja gt,$r1,L.5223201_forbegin_
        ld $r6,$r0,6
        addi $r6,$r6,16
        st $r6,$r0,6
        copyi $g3,1
        ld $r5,$r0,2
        addi $r5,$r5,15
        ld $r3,$r2,1
L.5235211_forend_:
        addi $r5,$r5,1 
        copy $r1,$r3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.5235211_forbegin_
L.f_glb_ps_K3x3_pp_s1_b_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_even_16_3x3_s1_be:
        st $r1,$r0,0 
L.578611_ifbegin_:
        #subi $r4,$r4,0 
        ja ne,$r4,L.578611_then_ 
        ja always,$r0,L.578611_else_ 
L.578611_then_:
        ld $base2,$r2,6
        ld $base0,$r2,8
        ld $incr2,$r2,10
        ja always,$r0,L.578611_ifend_ 
L.578611_else_:
        ld $base2,$r2,9
        ld $base0,$r2,8
        copyi $incr2,0
        ld $r6,$r0,2
        add $base2,$base2,$r6
L.578611_ifend_:
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_be 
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
        calla $r1,L.f_3x3_glb_s1_ps_be 
        addi $r0,$r0,11 
L.f_even_16_3x3_s1_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_odd_16_3x3_s1_be:
        st $r1,$r0,0 
L.578621_ifbegin_:
        #subi $r4,$r4,0 
        ja ne,$r4,L.578621_then_ 
        ja always,$r0,L.578621_else_ 
L.578621_then_:
        ld $base2,$r2,7
        ld $base0,$r2,8
        ld $incr2,$r2,10
        ja always,$r0,L.578621_ifend_ 
L.578621_else_:
        ld $base2,$r2,9
        ld $base0,$r2,8
        copyi $incr2,0
        ld $r6,$r0,2
        add $base2,$base2,$r6
L.578621_ifend_:
        subi $r0,$r0,11 
        st $incr1,$r0,5 
        st $incr2,$r0,4 
        st $base2,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_be 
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
        calla $r1,L.f_3x3_glb_s1_ps_be 
        addi $r0,$r0,11 
L.f_odd_16_3x3_s1_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_3x3_glb_s1_ps_be:
        st $r1,$r0,0 
        st $r6,$r0,8
        ld $base1,$r2,2
        add $base1,$base1,$r7
        #copyi $incr1,0
        # copyi $ctr,0
        filteri once,wt9,0,inactive
        addi $r7,$r7,32
        ld $base1,$r0,1
        st $base1,$r0,9
        ld $base0,$r0,2
        ld $base2,$r0,3
        shli $r3,$g7,18
        add $base0,$base0,$r3
        st $base0,$r0,10
        add $base2,$base2,$r3
        st $base2,$r0,6
        ld $incr1,$r2,5
        copyi $r4,0
        sub $base1,$base1,$incr1
        subi $base1,$base1,2
        #copyi $incr0,0
        #copy $incr2,$incr0
        filteri once,in6,0x3f,inactive
        filteri once,in6,0x01,inactive
        copy $incr0,$incr1
        #ld $incr2,$r0,4
L.721101_ifbegin_:
        #subi $incr2,$incr2,0 
        ja eq,$incr2,L.721101_then_ 
        ja always,$r0,L.721101_else_ 
L.721101_then_:
        ja always,$r0,L.721101_ifend_ 
L.721101_else_:
        add $base2,$base2,$r4
L.721101_ifend_:
        ld $ctr,$r2,5
        shri $ctr,$ctr,1
        subi $ctr,$ctr,2
        filteri loop,in6,0x1,x1,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in6,0x3f,x1,partial,global
        #ld $incr1,$r2,5
       # ld $incr2,$r0,4
        # copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
	#add $base2,$base2,$incr2
        copyi $r4,8
        ld $r3,$r2,5
        shri $r3,$r3,3
        subi $r3,$r3,2
L.1687_ifbegin_:
        #subi $r3,$r3,0 
        ja ne,$r3,L.1687_then_ 
        ja always,$r0,L.1687_else_ 
L.1687_then_:
L.192_forinit_:
        copy $r6,$r3 
L.192_forbegin_:
        ld $base1,$r0,9
        subi $base1,$base1,2
        add $base1,$base1,$r4
        ld $base0,$r0,10
        ld $base2,$r0,6
        add $base0,$base0,$r4
        #copyi $incr0,0x0
        #copy $incr2,$incr0
        filteri once,in6,0,inactive
        copy $incr0,$incr1
        ld $incr2,$r0,4
L.721102_ifbegin_:
        ja eq,$incr2,L.721102_then_ 
        ja always,$r0,L.721102_else_ 
L.721102_then_:
        ja always,$r0,L.721102_ifend_ 
L.721102_else_:
        add $base2,$base2,$r4
L.721102_ifend_:
        ld $ctr,$r2,5
        shri $ctr,$ctr,1
        subi $ctr,$ctr,2
        filteri loop,in6,0,x1,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in6,0x3f,x1,partial,global
        #ld $incr1,$r2,5
        #ld $incr2,$r0,4
        #copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
	#add $base2,$base2,$incr2
        addi $r4,$r4,8
L.192_forend_:
        subi $r6,$r6,1 
        ja ne,$r6,L.192_forbegin_
        ja always,$r0,L.1687_ifend_ 
L.1687_else_:
L.1687_ifend_:
        ld $base1,$r0,9
        ld $base0,$r0,10
        ld $base2,$r0,6
        add $base1,$base1,$r4
        add $base0,$base0,$r4
        subi $base1,$base1,2
        # copyi $incr0,0x0
        #copy $incr2,$incr0
        filteri once,in6,0x20,inactive
        ld $incr2,$r0,4
L.721103_ifbegin_:
        ja eq,$incr2,L.721103_then_ 
        ja always,$r0,L.721103_else_ 
L.721103_then_:
        ja always,$r0,L.721103_ifend_ 
L.721103_else_:
        add $base2,$base2,$r4
L.721103_ifend_:
        ld $ctr,$r2,5
        shri $ctr,$ctr,1
        subi $ctr,$ctr,2
        filteri loop,in6,0x20,x1,partial,global
      #  copyi $incr0,0
       # copyi $incr1,0
      #  copyi $incr2,0
        filteri once,in6,0x3f,x1,partial,global
        #ld $incr1,$r2,5
        #ld $incr2,$r0,4
        # copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
	#add $base2,$base2,$incr2
        ld $r3,$r2,5
        sub $base1,$base1,$r3
        subi $r3,$r3,10
        sub $base1,$base1,$r3
        st $base1,$r0,9
L.f_3x3_glb_s1_ps_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
