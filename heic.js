// ISO BMFF auxiliary image extraction. Promote the explicitly identified depth item
// to the primary image in a temporary copy; original file remains unchanged.
export function depthHEIC(buffer){
 const d=new DataView(buffer), b=new Uint8Array(buffer), end=b.length;
 const num=(p,n)=>{if(p<0||p+n>end)throw Error('Truncated HEIF');let v=0;for(let i=0;i<n;i++)v=v*256+b[p+i];return v};
 const type=p=>String.fromCharCode(...b.subarray(p,p+4));
 function boxes(s,e){const a=[];while(s+8<=e){let n=num(s,4),h=8;if(n===1){n=num(s+8,8);h=16}else if(!n)n=e-s;if(n<h||s+n>e)throw Error('Invalid HEIF box');a.push({s,p:s+h,e:s+n,t:type(s+4)});s+=n}return a}
 const meta=boxes(0,end).find(x=>x.t==='meta');if(!meta)return null;
 const children=boxes(meta.p+4,meta.e), pitm=children.find(x=>x.t==='pitm'), iprp=children.find(x=>x.t==='iprp');if(!pitm||!iprp)return null;
 const props=boxes(iprp.p,iprp.e), ipco=props.find(x=>x.t==='ipco');if(!ipco)return null;
 const list=boxes(ipco.p,ipco.e), aux=new Map();list.forEach((x,i)=>{if(x.t==='auxC'){let p=x.p+4,q=p;while(q<x.e&&b[q])q++;const urn=new TextDecoder().decode(b.subarray(p,q));if(/(?:depth|disparity)(?:$|[.:_-])|urn:mpeg:hevc:2015:auxid:2$/i.test(urn))aux.set(i+1,{urn,box:x})}});
 const pn=b[pitm.p]===0?2:4, primary=num(pitm.p+4,pn), candidates=[];
 for(const a of props.filter(x=>x.t==='ipma')){const version=b[a.p],wide=(num(a.p+1,3)&1)!==0;let p=a.p+4,count=num(p,4);p+=4;for(let i=0;i<count;i++){const n=version<1?2:4,id=num(p,n);p+=n;const c=num(p++,1);for(let j=0;j<c;j++){const v=num(p,wide?2:1);p+=wide?2:1;const prop=aux.get(v&(wide?32767:127));if(prop)candidates.push({id,...prop});}if(p>a.e)throw Error('Invalid property association')}}
 const iref=children.find(x=>x.t==='iref'), refs=iref?boxes(iref.p+4,iref.e):[], rn=iref&&b[iref.p]!==0?4:2;
 const links=refs.filter(x=>x.t==='auxl'||x.t==='dimg');
 const related=candidates.filter(c=>links.some(x=>{if(x.t!=='auxl'||num(x.p,rn)!==c.id)return false;const count=num(x.p+rn,2);for(let i=0;i<count;i++)if(num(x.p+rn+2+i*rn,rn)===primary)return true;return false}));
 const item=related[0];if(!item)return null;
 if(pn===2&&item.id>65535)throw Error('Depth item ID exceeds primary ID field');
 const copy=b.slice(), v=new DataView(copy.buffer);if(pn===2)v.setUint16(pitm.p+4,item.id);else v.setUint32(pitm.p+4,item.id);
 const free=x=>copy.set([102,114,101,101],x.s+4);
 // Detach only the selected auxiliary relationship. Keep grid/tile dependencies.
 for(const x of refs)if(x.t==='auxl'&&num(x.p,rn)===item.id)free(x);
 // Keep the property index stable but remove the auxiliary designation and its
 // essential association bit by replacing the association with index zero.
 for(const a of props.filter(x=>x.t==='ipma')){const wide=(num(a.p+1,3)&1)!==0,n=b[a.p]<1?2:4;let p=a.p+4,count=num(p,4);p+=4;for(let i=0;i<count;i++){const id=num(p,n);p+=n;const c=num(p++,1);for(let j=0;j<c;j++){const len=wide?2:1,idx=num(p,len)&(wide?32767:127);if(id===item.id&&aux.has(idx)){copy[p]=0;if(wide)copy[p+1]=0}p+=len}}}
 return {blob:new Blob([copy],{type:'image/heic'}),urn:item.urn,id:item.id};
}
