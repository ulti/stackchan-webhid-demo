    .section .rodata.face_models, "a"
    .balign 16
    .global g_msr_face_model_espdl
g_msr_face_model_espdl:
    .incbin "src/face_models/human_face_detect_msr_s8_v1.espdl"

    .balign 16
    .global g_mnp_face_model_espdl
g_mnp_face_model_espdl:
    .incbin "src/face_models/human_face_detect_mnp_s8_v1.espdl"
