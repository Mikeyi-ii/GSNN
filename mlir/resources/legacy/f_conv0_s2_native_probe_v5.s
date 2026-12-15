L.f_conv0_s2_native_probe_be:
        st $r1,$r0,0 
        copyi $spec,0xf8
        ld $r3,$r2,2
        ld $base1,$r2,3
        ld $base0,$r2,6
        ld $incr1,$r2,5
        subi $r0,$r0,8 
        st $incr1,$r0,7 
        st $base0,$r0,6 
        st $base1,$r0,5 
        st $r3,$r0,4 
#        st $r3,$r0,3 
        st $r3,$r0,2 
 #       st $r3,$r0,1 
        calla $r1,L.f_do_l0_top_be 
        addi $r0,$r0,8 
        copyi $g0,0
        wait ne,$g0
        copyi $spec,0xf8
        ld $r3,$r2,2
        ld $base1,$r2,3
        ld $base0,$r2,6
        ld $incr1,$r2,5
        subi $r0,$r0,8 
        st $incr1,$r0,7 
        st $base0,$r0,6 
        st $base1,$r0,5 
        st $r3,$r0,4 
 #       st $r3,$r0,3 
        st $r3,$r0,2 
  #      st $r3,$r0,1 
        calla $r1,L.f_do_l0_bottom_be 
        addi $r0,$r0,8 
        copyi $g0,0
L.f_conv0_s2_native_probe_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_do_l0_top_be:
        st $r1,$r0,0 
        copyi $r6,0
L.10_forinit_:
        copyi $r5,0 
L.10_forbegin_:
        st $r5,$r0,1
        wait eq,$g2
L.11_forinit_:
        copyi $r4,0 
L.11_forbegin_:
        st $r4,$r0,2
        ld $base1,$r0,4
        subi $r0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadweight_l0_be 
        addi $r0,$r0,2 
        st $base1,$r0,4
        ld $base1,$r0,5
        ld $base0,$r0,6
        shli $r3,$r4,18
        add $base0,$base0,$r3
        ld $r3,$r0,7
        ld $base2,$r2,9
        add $base2,$base2,$r6
        subi $r0,$r0,5 
        st $base2,$r0,4 
        st $r3,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_conv0_top_be 
        addi $r0,$r0,5 
        ld $r4,$r0,2
        addi $r6,$r6,16
L.11_forend_:
        addi $r4,$r4,1 
        copyi $r1,8 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.11_forbegin_
        copyi $g2,1
        wait eq,$g2
L.12_forinit_:
        copyi $r4,0 
L.12_forbegin_:
        st $r4,$r0,2
        ld $base1,$r0,4
        subi $r0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadweight_l0_be 
        addi $r0,$r0,2 
        st $base1,$r0,4
        ld $base1,$r0,5
        ld $base0,$r0,6
        shli $r3,$r4,18
        add $base0,$base0,$r3
        ld $incr1,$r0,7
        ld $base2,$r2,9
        add $base2,$base2,$r6
        subi $r0,$r0,5 
        st $base2,$r0,4 
        st $incr1,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_conv0_top_be 
        addi $r0,$r0,5 
        ld $r4,$r0,2
        addi $r6,$r6,16
L.12_forend_:
        addi $r4,$r4,1 
        copyi $r1,8 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.12_forbegin_
        copyi $g2,1
        ld $r5,$r0,1
        addi $r5,$r5,15
        ld $r3,$r2,1
L.10_forend_:
        addi $r5,$r5,1 
        copy $r1,$r3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.10_forbegin_
L.f_do_l0_top_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_3x3_glb_s1_ps_conv0_top_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $base0,$r0,2
        ld $incr1,$r0,3
        ld $base2,$r0,4
        shri $r7,$incr1,2
        subi $r7,$r7,2
        sub $base1,$base1,$incr1
        subi $base1,$base1,2
        copyi $r4,0
        copyi $r3,0
       # copyi $incr0,0
       # copyi $incr2,0
        filteri once,in9x2,0x1ff,inactive
        filteri once,in9x2,0x01,inactive
        shri $incr0,$incr1,1
        copy $ctr,$r7
        filteri loop,in9x2,0x01,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0x01,x2,partial,global
        #ld $incr1,$r0,3
        # copy $incr0,$incr1
	# add $base1,$base1,$incr1
	# add $base0,$base0,$incr1
        shri $r5,$incr1,4
        subi $r5,$r5,2
        copyi $r4,8
        copyi $r3,16
L.210_forinit_: 
L.210_forbegin_:
        ld $base1,$r0,1
        sub $base1,$base1,$incr1
        subi $base1,$base1,2
        add $base1,$base1,$r3
        ld $base0,$r0,2
        ld $base2,$r0,4
        add $base0,$base0,$r4
        #copyi $incr0,0
        filteri once,in9x2,0x1ff,inactive
        filteri once,in9x2,0,inactive
        #copy $incr0,$incr1
        #copy $ctr,$r7
        #subi $ctr,$ctr,1
        copy $ctr,$r7
        filteri loop,in9x2,0,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0,x2,partial,global
        #ld $incr1,$r0,3
        # copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
        addi $r4,$r4,8
        addi $r3,$r3,16
L.210_forend_:
        subi $r5,$r5,1 
        ja ne,$r5,L.210_forbegin_
        ld $base1,$r0,1
        sub $base1,$base1,$incr1
        subi $base1,$base1,2
        add $base1,$base1,$r3
        ld $base0,$r0,2
        ld $base2,$r0,4
        add $base0,$base0,$r4
        #copyi $incr0,0
        filteri once,in9x2,0x1ff,inactive
        filteri once,in9x2,0x100,inactive
        #copy $incr0,$incr1
        copy $ctr,$r7
        filteri loop,in9x2,0x100,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0x20,x2,partial,global
        #ld $incr1,$r0,3
        # copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
L.f_3x3_glb_s1_ps_conv0_top_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_loadweight_l0_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        copyi $incr1,32
        #copyi $ctr,0
        filteri once,wt9,0,inactive
L.f_loadweight_l0_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_do_l0_bottom_be:
        st $r1,$r0,0 
        copyi $r6,0
L.1022_forinit_:
        copyi $r5,0 
L.1022_forbegin_:
        st $r5,$r0,1
        wait eq,$g2
L.1122_forinit_:
        copyi $r4,0 
L.1122_forbegin_:
        st $r4,$r0,2
        ld $base1,$r0,4
        subi $r0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadweight_l0_be 
        addi $r0,$r0,2 
        st $base1,$r0,4
        ld $base1,$r0,5
        ld $base0,$r0,6
        shli $r3,$r4,18
        add $base0,$base0,$r3
        ld $incr1,$r0,7
        muli $r3,$incr1,128
        add $base1,$base1,$r3
        addi $base0,$base0,16384
        ld $r3,$r0,7
        ld $base2,$r2,9
        add $base2,$base2,$r6
        subi $r0,$r0,5 
        st $base2,$r0,4 
        st $r3,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_conv0_top_be 
        addi $r0,$r0,5 
        ld $r4,$r0,2
        addi $r6,$r6,16
L.1122_forend_:
        addi $r4,$r4,1 
        copyi $r1,8 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.1122_forbegin_
        copyi $g2,1
        wait eq,$g2
L.1222_forinit_:
        copyi $r4,0 
L.1222_forbegin_:
        st $r4,$r0,2
        ld $base1,$r0,4
        subi $r0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_loadweight_l0_be 
        addi $r0,$r0,2 
        st $base1,$r0,4
        ld $base1,$r0,5
        ld $base0,$r0,6
        shli $r3,$r4,18
        add $base0,$base0,$r3
        ld $incr1,$r0,7
        muli $r3,$incr1,128
        add $base1,$base1,$r3
        addi $base0,$base0,16384
        ld $base2,$r2,9
        add $base2,$base2,$r6
        subi $r0,$r0,5 
        st $base2,$r0,4 
        st $incr1,$r0,3 
        st $base0,$r0,2 
        st $base1,$r0,1 
        calla $r1,L.f_3x3_glb_s1_ps_conv0_top_be 
        addi $r0,$r0,5 
        ld $r4,$r0,2
        addi $r6,$r6,16
L.1222_forend_:
        addi $r4,$r4,1 
        copyi $r1,8 
        sub $r1,$r1,$r4 
        ja gt,$r1,L.1222_forbegin_
        copyi $g2,1
        ld $r5,$r0,1
        addi $r5,$r5,15
        ld $r3,$r2,1
L.1022_forend_:
        addi $r5,$r5,1 
        copy $r1,$r3 
        sub $r1,$r1,$r5 
        ja gt,$r1,L.1022_forbegin_
L.f_do_l0_bottom_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
L.f_3x3_glb_s1_ps_conv0_bottom_be:
        st $r1,$r0,0 
        ld $base1,$r0,1
        ld $base0,$r0,2
        ld $incr1,$r0,3
        ld $base2,$r0,4
        shri $r7,$incr1,2
        subi $r7,$r7,2
        muli $r3,$incr1,127
        add $base1,$base1,$r3
        subi $base1,$base1,2
        copyi $r4,0
        copyi $r3,0
#        copyi $incr0,0
        copyi $incr2,0
        filteri once,in9x2,0x01,inactive
        filteri once,in9x2,0x01,inactive
        shri $incr0,$incr1,1
        copy $ctr,$r7
        filteri loop,in9x2,0x01,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0x3f,x2,partial,global
        #ld $incr1,$r0,3
        # copy $incr0,$incr1
	#add $base1,$base1,$incr1
	#add $base0,$base0,$incr1
        shri $r5,$incr1,4
        subi $r5,$r5,2
        copyi $r4,8
        copyi $r3,16
L.21022_forinit_: 
L.21022_forbegin_:
        ld $base1,$r0,1
        subi $base1,$base1,2
        add $base1,$base1,$r3
        ld $base0,$r0,2
        ld $base2,$r0,4
        add $base0,$base0,$r4
        #copyi $incr0,0
        filteri once,in9x2,0,inactive
        filteri once,in9x2,0,inactive
        #copy $incr0,$incr1
        copy $ctr,$r7
        filteri loop,in9x2,0,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0x3f,x2,partial,global
        #ld $incr1,$r0,3
       # copy $incr0,$incr1
	# add $base1,$base1,$incr1
	# add $base0,$base0,$incr1
        addi $r4,$r4,8
        addi $r3,$r3,16
L.21022_forend_:
        subi $r5,$r5,1 
        ja ne,$r5,L.21022_forbegin_
        ld $base1,$r0,1
        subi $base1,$base1,2
        add $base1,$base1,$r3
        ld $base0,$r0,2
        ld $base2,$r0,4
        add $base0,$base0,$r4
        #copyi $incr0,0
        filteri once,in9x2,0x100,inactive
        filteri once,in9x2,0x100,inactive
        #copy $incr0,$incr1
        copy $ctr,$r7
        filteri loop,in9x2,0x100,x2,partial,global
        #copyi $incr0,0
        #copyi $incr1,0
        #copyi $incr2,0
        filteri once,in9x2,0x3f,x2,partial,global
        #ld $incr1,$r0,3
        # copy $incr0,$incr1
	# add $base1,$base1,$incr1
	# add $base0,$base0,$incr1
L.f_3x3_glb_s1_ps_conv0_bottom_en:
        ld $r1,$r0,0 
        j always,$r1,$r1
