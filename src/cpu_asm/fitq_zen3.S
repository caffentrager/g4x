.intel_syntax noprefix

.section .rodata
.p2align 5
// Source dwords are [previous, current, next, unused] in both lanes.
// Fuse bswap(wc), the overlapping loads at byte offsets t-3, and
// bswap(state) into a single shuffle. Each result is little-endian.
.Lwindows:
    .byte 7,0,1,2, 6,7,0,1, 5,6,7,0, 4,5,6,7
    .byte 11,4,5,6, 10,11,4,5, 9,10,11,4, 8,9,10,11
.Lk0:
    .rept 2
    .long 0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423
    .endr
.Lk1:
    .rept 2
    .long 0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37
    .endr
.Lt4_words:
    .rept 4
    .byte 0,1,2,3
    .endr
    .rept 4
    .byte 4,5,6,7
    .endr
.Lt4_shifts:
    .long 0,2,4,6, 0,2,4,6
.Lt4_mask:
    .fill 8,4,0x03030303
.Lt5_words:
    // Select w0,w0,w1,w1 | w2,w2,w0,w1 from the broadcast.
    .byte 4,5,6,7, 4,5,6,7, 8,9,10,11, 8,9,10,11
    .byte 12,13,14,15, 12,13,14,15, 4,5,6,7, 8,9,10,11
.Lt5_shifts:
    .long 0,3,0,3, 0,3,6,7
.Lt5_mask:
    .fill 6,4,0x07070707
    .long 0x03030303, 0x01010101
.Lt5_extra_shifts:
    .long 32,32,32,32, 32,32,4,5
.Lt5_extra_mask:
    .long 0,0,0,0, 0,0,0x04040404,0x06060606
.Linterleave:
    .long 0,4,1,5, 2,6,3,7
.Lnibble:
    .long 0x0f0f0f0f
.Lones:
    .word 1

.text
// Eight consecutive steps produce two complete rows in ymm0.
.macro decode_pair bits, g
    .if \g == 0
        vmovdqu xmm0, [rdi]
        vpalignr xmm0, xmm0, [rdi + 48], 12
        vinserti128 ymm0, ymm0, xmm0, 1
    .else
        vbroadcasti128 ymm0, [rdi + 8*\g - 4]
    .endif
    vpshufb ymm0, ymm0, ymm4
    vpmulld ymm1, ymm0, [rip + .Lk0]
    vpmulld ymm0, ymm0, [rip + .Lk1]

    .if \bits == 4
        vpbroadcastq ymm2, [rdi + 64 + 8*\g]
        vpshufb ymm2, ymm2, [rip + .Lt4_words]
        vpsrlvd ymm2, ymm2, [rip + .Lt4_shifts]
        vpand ymm2, ymm2, [rip + .Lt4_mask]
        vpslld ymm2, ymm2, 2
    .else
        // Load [unused,w0,w1,w2] without reading past the last tile.
        // Steps 6 and 7 also need bits from w1 and w2 respectively.
        vbroadcasti128 ymm2, [rdi + 60 + 12*\g]
        vpshufb ymm3, ymm2, [rip + .Lt5_words]
        vpsrlvd ymm2, ymm2, [rip + .Lt5_extra_shifts]
        vpsrlvd ymm3, ymm3, [rip + .Lt5_shifts]
        vpand ymm2, ymm2, [rip + .Lt5_extra_mask]
        vpand ymm3, ymm3, [rip + .Lt5_mask]
        vpor ymm2, ymm2, ymm3
        vpslld ymm3, ymm2, 3
        vpsubb ymm2, ymm3, ymm2       // 7*f
    .endif

    vpsrld ymm3, ymm1, 4
    vpand ymm0, ymm0, ymm5
    vpand ymm1, ymm1, ymm5
    vpand ymm3, ymm3, ymm5
    vpaddb ymm0, ymm0, ymm1
    vpaddb ymm0, ymm0, ymm3
    .if \bits == 5
        vpslld ymm0, ymm0, 2          // c <= 45, no carry between bytes
    .endif
    vpaddb ymm0, ymm0, ymm2
.endm

.macro dot_pair bits, fp, g, acc
    decode_pair \bits, \g
    .if \fp
        vextracti128 xmm2, ymm0, 1
        vpmovzxbd ymm1, xmm0
        vpsrldq xmm0, xmm0, 8
        vpmovzxbd ymm3, xmm2
        vpsrldq xmm2, xmm2, 8
        vpmovzxbd ymm0, xmm0
        vpmovzxbd ymm2, xmm2
        vcvtdq2ps ymm1, ymm1
        vcvtdq2ps ymm3, ymm3
        vcvtdq2ps ymm0, ymm0
        vcvtdq2ps ymm2, ymm2
        vmulps ymm1, ymm1, ymm6
        vmulps ymm3, ymm3, ymm6
        vfmadd231ps ymm1, ymm0, ymm7
        vfmadd231ps ymm3, ymm2, ymm7
        vhaddps ymm0, ymm1, ymm3
        vaddps \acc, \acc, ymm0
    .elseif \bits == 4
        // Even x = -128 gives |pair| <= 2*57*128 < 32768.
        vpmaddubsw ymm0, ymm0, ymm7
        vpmaddwd ymm0, ymm0, ymm6
        vpaddd \acc, \acc, ymm0
    .else
        // A pair can reach 2*229*128. Widen before multiplying.
        vextracti128 xmm1, ymm0, 1
        vpmovzxbw ymm0, xmm0
        vpmovzxbw ymm1, xmm1
        vpmaddwd ymm0, ymm0, ymm7
        vpmaddwd ymm1, ymm1, ymm7
        vphaddd ymm0, ymm0, ymm1
        vpaddd \acc, \acc, ymm0
    .endif
.endm

// Sum four pairs of rows. Each 128-bit lane contains four partials
// for one row after the optional qword permutation.
.macro reduce_rows bits, fp, a, b, c, d, offset
    .if \fp || \bits == 5
        .irp v,\a,\b,\c,\d
            vpermq \v, \v, 0xd8
        .endr
    .endif
    .if \fp
        vhaddps ymm0, \a, \b
        vhaddps ymm1, \c, \d
        vhaddps ymm0, ymm0, ymm1
    .else
        vphaddd ymm0, \a, \b
        vphaddd ymm1, \c, \d
        vphaddd ymm0, ymm0, ymm1
    .endif
    vpermd ymm0, ymm2, ymm0
    vmovdqu [rcx + \offset], ymm0
.endm

// SysV leaf functions. rdi = tiles, rsi = x, edx = K, rcx = result.
.macro band name, bits, fp
    .p2align 5
    .globl \name
    .type \name, @function
\name:
    vmovdqa ymm4, [rip + .Lwindows]
    vpbroadcastd ymm5, [rip + .Lnibble]
    .if !\fp && \bits == 4
        vpbroadcastw ymm6, [rip + .Lones]
    .endif
    .irp v,ymm8,ymm9,ymm10,ymm11,ymm12,ymm13,ymm14,ymm15
        vpxor \v, \v, \v
    .endr
    .p2align 5
.Ltile\@:
    prefetcht0 [rdi + 32*\bits]
    prefetcht0 [rdi + 32*\bits + 64]
    .if \bits == 5
        prefetcht0 [rdi + 32*\bits + 128]
    .endif
    .if \fp
        vmovups ymm6, [rsi]
        vmovups ymm7, [rsi + 32]
        add rsi, 64
    .else
        .if \bits == 4
            vbroadcasti128 ymm7, [rsi]
        .else
            vpmovsxbw ymm7, [rsi]
        .endif
        add rsi, 16
    .endif
    dot_pair \bits, \fp, 0, ymm8
    dot_pair \bits, \fp, 1, ymm9
    dot_pair \bits, \fp, 2, ymm10
    dot_pair \bits, \fp, 3, ymm11
    dot_pair \bits, \fp, 4, ymm12
    dot_pair \bits, \fp, 5, ymm13
    dot_pair \bits, \fp, 6, ymm14
    dot_pair \bits, \fp, 7, ymm15
    add rdi, 32*\bits
    sub edx, 16
    jnz .Ltile\@

    vmovdqa ymm2, [rip + .Linterleave]
    reduce_rows \bits, \fp, ymm8, ymm9, ymm10, ymm11, 0
    reduce_rows \bits, \fp, ymm12, ymm13, ymm14, ymm15, 32
    vzeroupper
    ret
    .size \name, .-\name
.endm

band g4x_zen3_t4_band_a8,  4, 0
band g4x_zen3_t5_band_a8,  5, 0
band g4x_zen3_t4_band_f32, 4, 1
band g4x_zen3_t5_band_f32, 5, 1

.section .note.GNU-stack,"",@progbits
