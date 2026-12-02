# Mixed-text margins against training compute (Fig. ScaleMargins).
# Data: ScaleMargins.csv, written by scripts/make_tables.py (do not edit by hand).
# Build from this folder:  gnuplot ScaleMargins.plt  (EPS)   gnuplot -e "fmt='pdf'" ScaleMargins.plt  (PDF)
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,2.6in", fmt)
set output "ScaleMargins." . fmt
set encoding utf8
set minussign

#set grid
#set logscale y
#set format y "10^{/*0.7 %L}"

set datafile separator ","
set logscale x
set format x "10^{/*0.7 %L}"
set xr [2e16:1e19]
set yr [0:0.4]
set xtics ("5·10^{/*0.7 16}" 5e16, "5·10^{/*0.7 17}" 5e17, "5·10^{/*0.7 18}" 5e18)
set ytics 0.05
set xzeroaxis

set multiplot layout 1,2
set xlabel "training compute per system [FLOPs]"
set ylabel "loss margin over mono_s [nats/token]" noenhanced
set key left top Left reverse samplen 2.5
plot "ScaleMargins.csv" every ::1 u 1:4 w lp lt 1 lw 2 lc rgb "red" pt 7 ps 0.7 t "inline (held out)", \
     "" every ::1 u 1:5 w lp lt 1 lw 2 lc rgb "blue" dt (14,10) pt 5 ps 0.7 t "marked (held out)", \
     "" every ::1 u 1:2 w lp lt 1 lw 2 lc rgb "black" dt (20,10,5,10) pt 9 ps 0.8 t "blank lines (gate's format)", \
     "" every ::1 u 1:3 w lp lt 1 lw 2 lc rgb "web-green" pt 13 ps 0.8 t "long"
set ylabel "loss margin over BTX [nats/token]"
unset key
plot "ScaleMargins.csv" every ::1 u 1:10 w lp lt 1 lw 2 lc rgb "red" pt 7 ps 0.7, \
     "" every ::1 u 1:11 w lp lt 1 lw 2 lc rgb "blue" dt (14,10) pt 5 ps 0.7, \
     "" every ::1 u 1:8 w lp lt 1 lw 2 lc rgb "black" dt (20,10,5,10) pt 9 ps 0.8, \
     "" every ::1 u 1:9 w lp lt 1 lw 2 lc rgb "web-green" pt 13 ps 0.8
unset multiplot
