# E51 · Weighted / gated concatenation · 3 Desember 2026

Diotorisasi pengguna setelahserahterimaE50. Modeweighted(default):2logitsoftmaxglobal;gated:Linear1024→2shared antartrait,input fiturjawaban. Concat768+256tetap1024,2alpha mengembalikanskalaconcat saatalpha0,5. Inisialisasinol dalamfork_rng;dimensiheadlama tetap. BobotvalidasidisimpansebagaiAuditFusion,bukankontribusikausal. Satu mode perrun;mode berbeda menghasilkan folder/configberbeda. Hipotesis:bobotencoderperluadaptasidibandingconcatsetara. Risiko gatekolaps/overfit.

Kontrolarsitektur/resepE48,rasioOrg1,2/Lang1/Mech1;WD0,01,warmup0,1,
encoder5e-6/head1e-4,rubrik3e-5,EMA,25epoch/patience5,batch8micro1 tetap.
Checkpoint4traitQWKtieNRMSE4 mengikutiKONTROL E50, bukan objective5outputE48.
Jadi dibandingE48historis bukanablasioperator/lossmurni;bandingkan juga
kontrolE50. Tidakmengadopsirasio1,5E50yangbelummengungguliE48test.
Satu konfigurasi perrun,5CVbaru+1refit/test. Inputdataset/rubrikGithubterpin
besertachecksumotomatis,sama2688jawabanvalid/2148dev/540test.
TanpaLLM/cosine/kalibrasithreshold/HPObaru. Testlamaeksploratif,OOFpostselection.

Sumbermetode:inventarisfusionpenulis,PREPLAN_FUSION_AES.md,danstrukturrelasi
multitraitPRO/WANdalamregister. IniADAPTASILOKAL,bukanreplikasipaperatau
klaimrumusbaru/angkabarulolosfilter5tahun/Q1–Q3/SINTA1–2. Tidak ada rekomendasi
angkaoptimum yangbolehdiatribusi kepaper. BelumhasilpenelitianGPU.

Kodefingerprint `89ad69d9de7129aadff1eb8ea74c31e767c49cfef483966c47cfbc2b546847af`.
Uji:`HF_HOME=/tmp/e51-hf PYTHONPATH=/tmp/e45-tf448 .venv/bin/python scripts/check_reset_e51_e52.py`.
LulusCPUactualrandomRoBERTa4layer768,gradient/EMA/2epoch,orchestration5fold,
selectionlockdanZIPfixtureuntukkeduamodefusiondanconsistency. Weighted/gated
awalidentikconcateksak;consistencyformula/gradkeduasisi diperiksa.
TidakmenjalankanGPUpretrained;tidakmenganggapfixturesebagaibuktimetrik.
