// node run.mjs SEED > SEED.csv
import assert from 'node:assert/strict'
const {sin,cos,PI,min,max,log,sqrt}=Math, tau=2*PI
const seed=Number(process.argv[2])
let state
function rand(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/2**32}
const vec=f=>Array.from({length:100},(_,i)=>f(i))
const zero=vec(()=>0), uniform=()=>vec(()=>10*rand()-5)
const a=vec(i=>sin(i+1)), b=vec(i=>cos(i+1))
const A=vec(i=>vec(j=>sin((i+1)*(j+1)))), B=vec(i=>vec(j=>cos(i+j+2)))
const s=zero.slice(),c=zero.slice()
function score(x,k,g){
 let f=0,sum=-10
 if(g)g.fill(0)
 for(let i=0;i<100;i++){
  const u=x[i]
  f+=u*u+10*(1-cos(tau*u))
  if(g)g[i]+=2*u+10*tau*sin(tau*u)
  if(k>=2){
   sum+=u
   if(i<99){
    const r=u*x[i+1]-a[i]
    f+=5*r*r
    if(g){g[i]+=10*r*x[i+1];g[i+1]+=10*r*u}
   }
   if(i<90){
    const r=u+x[i+10]-b[i]
    f+=3*r*r
    if(g){g[i]+=6*r;g[i+10]+=6*r}
   }
  }else if(i<99){
   const r=u*x[i+1]-a[i]
   f+=5*r*r
   if(g){g[i]+=10*r*x[i+1];g[i+1]+=10*r*u}
  }
  if(k===3){
   s[i]=sin(u);c[i]=cos(u)
   for(let j=0;j<i;j++){
    const p=x[j]*u-A[i][j],q=s[i]*c[j]+c[i]*s[j]-B[i][j]
    f+=.1*(p*p+q*q)
    if(g){
     const t=q*(c[i]*c[j]-s[i]*s[j])
     g[i]+=.2*(p*x[j]+t);g[j]+=.2*(p*u+t)
    }
   }
  }
 }
 if(k>=2){
  f+=2*sum*sum
  if(g)for(let i=0;i<100;i++)g[i]+=4*sum
 }
 return f
}
const clip=u=>min(5,max(-5,u))
for(const k of [1,2,3]){
 const test=vec(i=>sin(i)),g=zero.slice()
 score(test,k,g)
 for(let i=0;i<100;i++){
  const y=test.slice();y[i]+=1e-5
  const z=test.slice();z[i]-=1e-5
  assert(Math.abs((score(y,k)-score(z,k))/2e-5-g[i])<1e-4)
 }
 console.log([seed,k,'zero',1,score(zero,k)].join(','))
 for(const method of ['random','GA','GAzero','coordinate','gradient','zeroGradient']){
  state=seed
  let n=0,best=Infinity
  function evaluate(x,grad){
   const f=score(x,k,grad)
   best=min(f,best)
   if([100,1000,5000,10000].includes(++n))console.log([seed,k,method,n,best].join(','))
   return f
  }
  if(method==='random')while(n<10000)evaluate(uniform())
  if(method.startsWith('GA')){
   const individual=x=>({x,f:evaluate(x)})
   let pop=Array.from({length:50},(_,i)=>individual(method==='GAzero'&&i===0?zero.slice():uniform()))
   const pick=()=>pop[Math.floor(rand()*50)]
   const sort=(a,b)=>a.f-b.f
   const parent=()=>[pick(),pick(),pick()].sort(sort)[0].x
   while(n<10000){
    const next=pop.sort(sort).slice(0,2)
    while(next.length<50&&n<10000){
     const u=parent(),v=parent(),cross=rand()<.8
     next.push(individual(vec(i=>{
      let w=cross&&rand()<.5?v[i]:u[i]
      if(rand()<.02)w+=.5*sqrt(-2*log(1-rand()))*cos(tau*rand())
      return clip(w)
     })))
    }
    pop=next
   }
  }
  if(method==='coordinate'){
   let x=zero.slice(),f=evaluate(x)
   for(const step of [1,.1,.01,.001,.0001]){
    for(let r=0;r<10;r++){
     const order=vec(i=>i)
     for(let i=99;i>0;i--){let j=Math.floor(rand()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
     for(const i of order){
      const u=x[i];let w=u
      for(const sign of [-1,1]){
       if(n===10000)break
       x[i]=clip(u+step*sign)
       const h=evaluate(x)
       if(h<f){f=h;w=x[i]}
      }
      x[i]=w
     }
    }
   }
  }
  if(method.endsWith('radient')){
   // 100 restarts, 100 projected gradient evaluations each
   while(n<10000){
    let x=method==='zeroGradient'&&!n?zero.slice():uniform()
    for(let t=0;t<100;t++){
     evaluate(x,g)
     x=x.map((v,i)=>clip(v-.001*g[i]))
    }
   }
  }
 }
}
