// MetalFX Multi Frame Generation. MIT License, see LICENSE.
#pragma once
#include <math.h>

typedef struct {
    double period, balance, measured;
    unsigned samples, cooldown;
} MFGPacer;

// One bounded fractional refresh balance. Feedback from slow drawable
// acquisition prevents a lower display rate feeding back as extra demand.
static inline int MFGFactorWithMargin(MFGPacer *p, int mode, int hz,
        double dt, double delay, double wait, double margin) {
    if (dt <= 0 || dt > .100 || !isfinite(dt) || hz < 90) {
        *p = (MFGPacer){0};
        return 2;
    }
    p->measured += (p->measured ? .10 : 1) * (dt-p->measured);
    // At 30 Hz the app can be three real frames ahead even without
    // congestion. Drain that lead before input rather than oscillating
    // between two and four on an otherwise healthy 120 Hz display.
    if (wait > .045 || (delay > .130 && wait > .020)) p->cooldown = 6;
    if (p->cooldown) {
        p->cooldown--;
        p->balance = p->period = 0;
        return 2;
    }
    if (mode == 3 || mode == 4) return mode;
    if (mode != 5) return 2;
    // Use changing frame times only after startup. Do not accumulate missed
    // display slots after a stall. Always reserve the final slot for real.
    double interval = fmin(4.5/hz, fmax(1.5/hz, dt));
    p->period += (p->period ? .12 : 1) * (interval-p->period);
    if (++p->samples < 4) return 2;
    double slots = p->period*hz;
    if (margin>0 && isfinite(delay) && isfinite(wait)) {
        // A 4x group fills more slots but also pushes the final real frame
        // back. Keep some refresh capacity free when the queue has a lead.
        // Leave GPU-bound pairs alone when drawables are readily available.
        double excess=fmax(0,delay*hz-7.2);
        double queued=fmin(1,fmax(0,wait*hz*2.5));
        slots -= fmin(.85,excess*margin)*queued;
    } else if (wait*hz > .85 && delay > .075) slots -= fmin(.45, (delay-.075)*12);
    if (fabs(slots-3) < .055) slots = 3;
    p->balance += fmin(2, fmax(0, slots-2));
    int extra = (int)floor(p->balance+.5);
    p->balance -= extra;
    return 2 + extra;
}
static inline int MFGFactor(MFGPacer *p, int mode, int hz, double dt, double delay, double wait) {
    return MFGFactorWithMargin(p,mode,hz,dt,delay,wait,0);
}

// Positive feedback from queueing would otherwise make Automatic choose a
// higher multiplier each time nextDrawable blocks. Preserve a little lead
// while the workload is changing. No wait without a recent valid pair.
static inline double MFGSpacing(int mode,int hz,double period,double age) {
    if (hz < 90 || mode < 3 || mode > 5 || age <= 0) return 0;
    double target = (mode == 5) ? fmin(period-.0012, 1./38) : (double)mode/hz;
    double correction = fmin(.0025, fmax(-.0012,(age-.052)*.075));
    return fmax(0,target+correction);
}

// Distribute spare refreshes without delaying a real presentation. Only
// custom inserts may add a hold. Never wait for more than one extra tick.
static inline double MFGHold(int index,int factor,int hz,double period,double elapsed) {
    if (index<=1 || index>=factor || hz<=0 || !(period>0 && period<=.100)) return 0;
    int ticks=(int)fmin(factor*2,floor(period*hz+.10));
    int due=index*ticks/factor;
    int steps=due-(index-1)*ticks/factor;
    if (steps<2 || elapsed*hz>=due-1.25) return 0;
    return 1.65/hz;
}
