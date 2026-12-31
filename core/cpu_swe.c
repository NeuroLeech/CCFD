/* The step of core/torch_swe.py and its hand-written adjoint, single-threaded, float32.
   See core/cpu_swe.py. Vectors at a vertex are held as two components in its tangent plane,
   which is exact: gather() projects onto that plane and the Coriolis term rotates in it. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef float R;
typedef struct {
  int nV, nE, nF, nP;                 /* nP: non-zeros of the drive profiles */
  const int *Ei, *Ej;
  const R *g4;                        /* nE x 4: g_i.e1 g_i.e2 (at Ei), g_j.e1 g_j.e2 (at Ej) */
  const R *f, *invd, *l, *invA, *invAe, *mask;
  const int *vE, *tV; const R *vC;    /* circulation: 3 edges, 3 coefficients, 3 vertices per face */
  const R *invW;
  const int *Pk, *Pv; const R *Pw;    /* drive profile triplets: input, vertex, weight */
  R nlf, nla, dt, g;
} M;
#define V2(a) ((a)*2)

static void gather(const M*m, const R*u, R*U){
  memset(U,0,sizeof(R)*2*m->nV);
  for(int e=0;e<m->nE;e++){ const R*g=m->g4+4*e; R*a=U+2*m->Ei[e],*b=U+2*m->Ej[e]; R x=u[e];
    a[0]+=g[0]*x; a[1]+=g[1]*x; b[0]+=g[2]*x; b[1]+=g[3]*x; }
  for(int v=0;v<m->nV;v++){ U[2*v]*=m->invA[v]; U[2*v+1]*=m->invA[v]; }
}
/* out_e = invAe (g_i.W_i + g_j.W_j) */
static void scatter(const M*m, const R*W, R*out){
  for(int e=0;e<m->nE;e++){ const R*g=m->g4+4*e; const R*a=W+2*m->Ei[e],*b=W+2*m->Ej[e];
    out[e]=(g[0]*a[0]+g[1]*a[1]+g[2]*b[0]+g[3]*b[1])*m->invAe[e]; }
}
static void rot(const M*m,const R*f,const R*U,R*W){
  for(int v=0;v<m->nV;v++){ W[2*v]=-f[v]*U[2*v+1]; W[2*v+1]=f[v]*U[2*v]; }
}
static void vort(const M*m,const R*u,R*z){
  memset(z,0,sizeof(R)*m->nV);
  for(int t=0;t<m->nF;t++){ const int*e=m->vE+3*t,*v=m->tV+3*t; const R*c=m->vC+3*t;
    R s=c[0]*u[e[0]]+c[1]*u[e[1]]+c[2]*u[e[2]]; z[v[0]]+=s; z[v[1]]+=s; z[v[2]]+=s; }
  for(int v=0;v<m->nV;v++) z[v]*=m->invW[v];
}
typedef struct { R *U,*U1,*W,*fr,*K,*rhs,*C,*C1,*u1,*dv,*tE,*tV,*tV2,*lC,*lr,*lu1,*lf,*gW; } S;
static S mk(const M*m){ S s; R**p=(R**)&s; for(size_t k=0;k<sizeof(S)/sizeof(R*);k++)
  p[k]=(R*)aligned_alloc(64,((sizeof(R)*(2*m->nV+m->nE+32))/64+1)*64); return s; }
static void fr(S*s){ R**p=(R**)s; for(size_t k=0;k<sizeof(S)/sizeof(R*);k++) free(p[k]); }

/* u,h (h already carries the drive) -> u,h in place; leaves U, fr, u1, U1, dv, hd in s */
static void fwd(const M*m,S*s,R*u,R*h,const R*H,const R*de,const R*dv_){
  const R dt=m->dt,g=m->g; const int nE=m->nE,nV=m->nV; const R*f=m->f;
  gather(m,u,s->U);
  if(m->nla!=0){
    for(int v=0;v<nV;v++) s->K[v]=g*h[v]+m->nla*0.5f*(s->U[2*v]*s->U[2*v]+s->U[2*v+1]*s->U[2*v+1]);
    vort(m,u,s->fr); for(int v=0;v<nV;v++) s->fr[v]=m->f[v]+m->nla*s->fr[v]; f=s->fr;
  } else for(int v=0;v<nV;v++) s->K[v]=g*h[v];
  for(int e=0;e<nE;e++) s->rhs[e]=u[e]-dt*(s->K[m->Ej[e]]-s->K[m->Ei[e]])*m->invd[e];
  rot(m,f,s->U,s->W); scatter(m,s->W,s->C);
  for(int e=0;e<nE;e++) s->u1[e]=s->rhs[e]+dt*s->C[e];
  gather(m,s->u1,s->U1); rot(m,f,s->U1,s->W); scatter(m,s->W,s->C1);
  for(int e=0;e<nE;e++) u[e]=(s->rhs[e]+0.5f*dt*(s->C[e]+s->C1[e]))*m->mask[e];
  memset(s->dv,0,sizeof(R)*nV);
  for(int e=0;e<nE;e++){ R x=m->l[e]*u[e]; s->dv[m->Ei[e]]+=x; s->dv[m->Ej[e]]-=x; }
  for(int v=0;v<nV;v++){ s->dv[v]*=m->invA[v];
    h[v]=(h[v]-dt*(H[v]+m->nlf*h[v])*s->dv[v])*dv_[v]; }
  for(int e=0;e<nE;e++) u[e]*=de[e];
}
/* adjoint of C(u,f)=invAe*g.(f J gather(u)): adds to lu, and to lf (d/df) given U=gather(u) */
static void adjC(const M*m,S*s,const R*f,const R*U,const R*lam,R*lu,R*lf){
  R*W=s->gW; memset(W,0,sizeof(R)*2*m->nV);
  for(int e=0;e<m->nE;e++){ const R*g=m->g4+4*e; R x=lam[e]*m->invAe[e]; R*a=W+2*m->Ei[e],*b=W+2*m->Ej[e];
    a[0]+=g[0]*x;a[1]+=g[1]*x;b[0]+=g[2]*x;b[1]+=g[3]*x; }
  for(int v=0;v<m->nV;v++){ R a=W[2*v],b=W[2*v+1];
    if(lf) lf[v]+=-a*U[2*v+1]+b*U[2*v];
    R q=f[v]*m->invA[v]; W[2*v]=q*b; W[2*v+1]=-q*a; }
  for(int e=0;e<m->nE;e++){ const R*g=m->g4+4*e; const R*a=W+2*m->Ei[e],*b=W+2*m->Ej[e];
    lu[e]+=g[0]*a[0]+g[1]*a[1]+g[2]*b[0]+g[3]*b[1]; }
}
/* lu,lh: cotangents of the step's outputs -> of its inputs (u, h with drive). gH,gse,gsv accumulate. */
static void bwd(const M*m,S*s,const R*u0,const R*h0,const R*uo,const R*ho,R*lu,R*lh,
                const R*H,const R*de,const R*dv_,double*gH,double*gse,double*gsv){
  const R dt=m->dt,g=m->g; const int nE=m->nE,nV=m->nV; const R*f=m->f; const int A=m->nla!=0;
  /* rebuild what the forward step held */
  gather(m,u0,s->U);
  if(A){ vort(m,u0,s->fr); for(int v=0;v<nV;v++) s->fr[v]=m->f[v]+m->nla*s->fr[v]; f=s->fr;
    for(int v=0;v<nV;v++) s->K[v]=g*h0[v]+m->nla*0.5f*(s->U[2*v]*s->U[2*v]+s->U[2*v+1]*s->U[2*v+1]);
    for(int e=0;e<nE;e++) s->rhs[e]=u0[e]-dt*(s->K[m->Ej[e]]-s->K[m->Ei[e]])*m->invd[e];
    rot(m,f,s->U,s->W); scatter(m,s->W,s->C);
    for(int e=0;e<nE;e++) s->u1[e]=s->rhs[e]+dt*s->C[e];
    gather(m,s->u1,s->U1); memset(s->lf,0,sizeof(R)*nV); }
  memset(s->dv,0,sizeof(R)*nV);
  for(int e=0;e<nE;e++){ R x=m->l[e]*(uo[e]/de[e]); s->dv[m->Ei[e]]+=x; s->dv[m->Ej[e]]-=x; }
  for(int v=0;v<nV;v++) s->dv[v]*=m->invA[v];
  if(gsv){ for(int v=0;v<nV;v++) gsv[v]-=(double)(lh[v]*ho[v]*dt*dv_[v]);
           for(int e=0;e<nE;e++) gse[e]-=(double)(lu[e]*uo[e]*dt*de[e]); }
  for(int v=0;v<nV;v++){ R q=lh[v]*dv_[v]; R x=-dt*q;
    if(gH) gH[v]+=(double)(x*s->dv[v]);
    s->tV[v]=x*(H[v]+m->nlf*h0[v])*m->invA[v];
    lh[v]=q+x*m->nlf*s->dv[v]; }
  for(int e=0;e<nE;e++){ R x=(lu[e]*de[e]+m->l[e]*(s->tV[m->Ei[e]]-s->tV[m->Ej[e]]))*m->mask[e];
    s->lr[e]=x; s->lC[e]=0.5f*dt*x; s->lu1[e]=0; }
  adjC(m,s,f,s->U1,s->lC,s->lu1,A?s->lf:0);
  for(int e=0;e<nE;e++){ s->lr[e]+=s->lu1[e]; s->lC[e]+=dt*s->lu1[e]; lu[e]=s->lr[e]; }
  adjC(m,s,f,s->U,s->lC,lu,A?s->lf:0);
  memset(s->tV,0,sizeof(R)*nV);
  for(int e=0;e<nE;e++){ R x=-dt*s->lr[e]*m->invd[e]; s->tV[m->Ej[e]]+=x; s->tV[m->Ei[e]]-=x; }
  for(int v=0;v<nV;v++) lh[v]+=g*s->tV[v];
  if(A){
    for(int v=0;v<nV;v++){ R q=m->nla*s->tV[v]*m->invA[v]; s->W[2*v]=q*s->U[2*v]; s->W[2*v+1]=q*s->U[2*v+1]; }
    for(int e=0;e<nE;e++){ const R*k=m->g4+4*e; const R*a=s->W+2*m->Ei[e],*b=s->W+2*m->Ej[e];
      lu[e]+=k[0]*a[0]+k[1]*a[1]+k[2]*b[0]+k[3]*b[1]; }
    for(int v=0;v<nV;v++) s->lf[v]*=m->nla*m->invW[v];
    for(int t=0;t<m->nF;t++){ const int*e=m->vE+3*t,*v=m->tV+3*t; const R*c=m->vC+3*t;
      R x=s->lf[v[0]]+s->lf[v[1]]+s->lf[v[2]]; lu[e[0]]+=c[0]*x; lu[e[1]]+=c[1]*x; lu[e[2]]+=c[2]*x; }
  }
}
static void drive(const M*m,const R*a,R*h){ for(int q=0;q<m->nP;q++) h[m->Pv[q]]+=a[m->Pk[q]]*m->Pw[q]; }

/* Steps t0 .. t0+n-1 of a run of N, from state u,h (updated in place); A is this stretch's drive, F and
   gF the whole run's frames. A stretch must start at 0 or just after a saved frame. Backward takes and
   returns the cotangents lu,lh of the state at its end and start.
   traj (n+1)x(nE+nV) or NULL. Returns the shallowest (H + h)/H met (1 without the
   flux term), or -1 at once when the sheet runs dry or the field blows up (frames unfinished). */
double swe_forward(const M*m,int t0,int n,R*u,R*h,int K,const R*A,const R*H,const R*de,const R*dv,int save,int mean,
                   int nk,const int*keep,R*F,R*traj,double*peak){
  S s=mk(m); const int nE=m->nE,nV=m->nV; R*acc=calloc(nV,4);
  int cnt=0,row=(t0+save-1)/save; double lo=1; double pk=0;
  for(int t=0;t<n;t++){
    drive(m,A+(size_t)t*K,h);
    if(traj){ R*q=traj+(size_t)t*(nE+nV); memcpy(q,u,4*nE); memcpy(q+nE,h,4*nV); }
    fwd(m,&s,u,h,H,de,dv);
    R mn=1,mx=0; for(int v=0;v<nV;v++){ R r=h[v]/H[v]; R a=1+r; mn=a<mn?a:mn; mx=r>mx?r:mx; }
    if(mn<lo) lo=mn; if(mx>pk) pk=mx;
    if(!(h[0]<1e6f && h[0]>-1e6f) || (m->nlf!=0 && lo<0)){ lo=-1; break; }
    if(mean){ for(int v=0;v<nV;v++) acc[v]+=h[v]; cnt++; }
    if((t0+t)%save==0){ R*o=F+(size_t)row*nk; R c=mean?1.0f/cnt:1; const R*x=mean?acc:h;
      for(int k=0;k<nk;k++) o[k]=x[keep[k]]*c; row++;
      if(mean){ memset(acc,0,4*nV); cnt=0; } }
  }
  if(traj && lo!=-1){ R*q=traj+(size_t)n*(nE+nV); memcpy(q,u,4*nE); memcpy(q+nE,h,4*nV); }
  /* without the flux term depth never enters, so h below -H is not a dry sheet */
  if(m->nlf==0 && lo!=-1) lo=1;
  *peak=pk; free(acc);fr(&s); return lo;
}
void swe_backward(const M*m,int t0,int n,int N,R*lu,R*lh,int K,const R*A,const R*H,const R*de,const R*dv,int save,int mean,
                  int nk,const int*keep,const R*gF,const R*traj,R*gA,double*gH,double*gse,double*gsv){
  S s=mk(m); const int nE=m->nE,nV=m->nV; R*ho=malloc(4*nV);
  for(int t=n-1;t>=0;t--){
    const int T=t0+t; int row=mean?(T+save-1)/save:T/save;                 /* the frame step t contributes to */
    if((mean && (size_t)row*save<(size_t)N) || (!mean && T%save==0)){
      R c=mean?(row==0?1.0f:1.0f/save):1; const R*q=gF+(size_t)row*nk;
      for(int k=0;k<nk;k++) lh[keep[k]]+=c*q[k]; }
    const R*in=traj+(size_t)t*(nE+nV),*out=in+nE+nV;
    memcpy(ho,out+nE,4*nV);                              /* the stored next h carries its drive */
    if(t<n-1){ const R*a=A+(size_t)(t+1)*K; for(int q=0;q<m->nP;q++) ho[m->Pv[q]]-=a[m->Pk[q]]*m->Pw[q]; }
    bwd(m,&s,in,in+nE,out,ho,lu,lh,H,de,dv,gH,gse,gsv);
    R*ga=gA+(size_t)t*K; for(int k=0;k<K;k++) ga[k]=0;
    for(int q=0;q<m->nP;q++) ga[m->Pk[q]]+=lh[m->Pv[q]]*m->Pw[q];
  }
  free(ho);fr(&s);
}
