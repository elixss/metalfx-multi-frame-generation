#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "../Sources/MFGPacer.h"

static double average(double fps, double age, double wait, double margin) {
    MFGPacer pacer={0};
    double total=0;
    for (int i=0;i<1200;i++) {
        int n=MFGFactorWithMargin(&pacer,5,120,1./fps,age,wait,margin);
        assert(n>=2 && n<=4);
        assert(isfinite(pacer.balance) && fabs(pacer.balance)<=.500001);
        if (i>=200) total+=n;
    }
    return total/1000.;
}

int main(void) {
    for (int fps=30;fps<=60;fps++) {
        assert(fabs(average(fps,.035,.002,.2)-120./fps)<.057);
        assert(average(fps,.095,.009,.2)<=average(fps,.035,.002,.2)+.001);
    }
    assert(average(30,.100,.008,.2)<3.35);
    assert(average(30,.100,0,.2)==4);
    MFGPacer p={0};
    assert(MFGFactor(&p,4,120,.025,.060,.005)==4);
    for (int i=0;i<6;i++) assert(MFGFactor(&p,4,120,.030,.125,i?.004:.05)==2);
    assert(MFGFactor(&p,4,120,.033,.08,.008)==4);
    assert(MFGFactor(&p,4,120,NAN,.030,.003)==2 && p.samples==0 && p.period==0);
    assert(MFGFactor(&p,4,60,.030,.030,.003)==2);
    assert(MFGFactor(&p,4,120,.201,.030,.003)==2);
    for (int i=0;i<100000;i++) {
        double seconds=.015+.02*(1+sin(i*.0017))+.004*sin(i*.27);
        int n=MFGFactorWithMargin(&p,5,120,seconds,.075+.015*sin(i*.05),.004,.2);
        assert(n>=2 && n<=4 && fabs(p.balance)<=.500001);
        assert(MFGHold(n,n,120,seconds,0)==0);
        assert(MFGHold(2,n,120,seconds,.2)==0);
    }
    puts("PASS cadence, queue pressure, low refresh, stalls and variable frame times");
}
