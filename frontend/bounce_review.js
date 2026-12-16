/* Exact-source-frame bounce inspection; estimates never replace source pixels. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  let job = null, data = null, event = null, frame = 0, point = null, bounds = null;
  let loading = false, processing = false, sequence = 0, decisionSequence = 0, objectUrl = null;
  let pointEdited = false;
  const image = el("bounce-image"), video = el("tracking-video");
  const url = path => "/api/umpire/tracking/"+job.id+path;
  const message = text => {el("bounce-message").textContent=text;};
  function showDecision() {
    const decision=data?.decision;
    const box=el("clip-decision");
    if (pointEdited) {
      box.className="clip-decision review";
      el("clip-decision-label").textContent="UNSAVED CONTACT";
      el("clip-decision-reason").textContent="Save the adjusted contact point to recalculate this call.";
      el("clip-decision-detail").textContent="The previous decision used the earlier contact point.";
      return;
    }
    box.className="clip-decision "+(decision?.outcome==="LEGAL" ? "legal" :
      decision?.outcome==="NO_BALL" ? "no_ball" : "review");
    const prefix=decision?.preview ? "Preview · " : decision?.status==="provisional" ? "Provisional · " :
      decision?.status==="reviewed" ? "Reviewed contact · " : "";
    el("clip-decision-label").textContent=prefix+(decision?.outcome_label || "REVIEW NEEDED");
    el("clip-decision-reason").textContent=decision?.reason || "Check the first bounce against the calibrated pitch.";
    const evidence=decision?.source_frame != null ?
      "Source frame "+decision.source_frame+" · contact uncertainty ±"+
      decision.contact_uncertainty_px+" px · "+
      (decision.status==="provisional" ? "Check adjacent frames before relying on this call." :
        decision.status==="reviewed" ? "Based on your saved contact point and pitch calibration." :
        "Automatic contact estimate; review the source frames.") :
      "No fair or no-ball call is made without a confirmed delivery and usable first bounce.";
    const score=Number.isFinite(decision?.confidence_score) ?
      " · Geometry confidence "+decision.confidence_score.toFixed(1)+"% (clearance score, not model probability)." : "";
    const first=decision?.event_id && data?.events?.length>1 ?
      " Confirm this is the first real bounce of the delivery." : "";
    el("clip-decision-detail").textContent=evidence+score+first;
  }
  function controls() {
    const ready = !!data && !!bounds && !loading && !processing;
    el("review-bounce-prev").disabled=!ready || frame<=data.start_frame;
    el("review-bounce-next").disabled=!ready || frame>=data.end_frame;
    el("bounce-home").disabled=!ready || !event;
    el("bounce-confirm").disabled=!ready || !point || event?.status==="rejected";
    el("bounce-reject").disabled=!ready || !event;
    el("bounce-reject").textContent=event?.status==="rejected" ? "Restore bounce candidate" : "Not a bounce / full toss";
    el("bounce-add").disabled=!data || loading || processing;
    el("bounce-update-video").disabled=!data || loading || processing || !data.events.length;
    el("bounce-event").disabled=loading || processing || !data?.events.length;
    el("bounce-zoom").disabled=loading || processing || !data;
    document.querySelectorAll("[data-bounce-nudge]").forEach(button=>{button.disabled=!ready || !point;});
  }
  async function response(path,options) {
    const r = await fetch(url(path),options);
    if (!r.ok) {const body=await r.json().catch(()=>({}));throw Error(body.detail || "Could not load bounce review.");}
    return r;
  }
  function paintPoint() {
    const marker=el("bounce-cross");
    el("bounce-point-coords").textContent=point ?
      "Source pixel: ("+Math.round(point[0])+", "+Math.round(point[1])+")" : "Select a contact point";
    marker.hidden=!pointEdited || !point || !bounds;
    if (marker.hidden) return;
    marker.style.left=((point[0]-bounds[0])/(bounds[2]-bounds[0])*100)+"%";
    marker.style.top=((point[1]-bounds[1])/(bounds[3]-bounds[1])*100)+"%";
  }
  function menu(selected) {
    el("bounce-event").replaceChildren(...data.events.map((e,i)=>new Option("Bounce "+(i+1)+" · frame "+e.frame+
      (e.status==="rejected" ? " · rejected" : ""),e.id)));
    if (selected) el("bounce-event").value=selected;
    event=data.events.find(e=>e.id===el("bounce-event").value) || null;
    el("bounce-play-type").value=event?.play_type || "unsure";
    el("bounce-kind").textContent=event?.status==="reviewed" ? "Reviewed" :
      event?.status==="rejected" ? "Rejected" : event ? "Candidate" : "No candidate";
    if (!event) el("bounce-evidence").textContent="No bounce was established from this track. Pause the video near contact, then add a bounce for review.";
    else if (event.status==="rejected") el("bounce-evidence").textContent="You marked this as a false bounce. It is excluded from delivery decisions; restore it if needed.";
    else if (event.status==="reviewed") el("bounce-evidence").textContent="Bounce frame and contact point selected by you.";
    else {
      const [first,last]=event.frame_interval;
      el("bounce-evidence").textContent=(first!==last ? "Contact timing is uncertain across frames "+first+"–"+last+". " : "Estimated bounce at this sampled frame. ")+
        (Number.isFinite(event.fit_uncertainty_px) ? "Fit spread: "+event.fit_uncertainty_px.toFixed(1)+" source pixels. " : "")+
        "Review the adjacent source frames to check contact.";
    }
  }
  async function refreshDecision() {
    if (!event || !job || !data) return;
    const selected=event.id, playType=el("bounce-play-type").value, id=job.id;
    const token=++decisionSequence;
    const query=new URLSearchParams({selected_event_id:selected,play_type:playType});
    const r=await response("/bounces?"+query);
    const updated=await r.json();
    if (token!==decisionSequence || job?.id!==id || event?.id!==selected ||
        el("bounce-play-type").value!==playType) return;
    data.decision={...updated.decision,preview:playType!==(event.play_type || "unsure")};
    showDecision();
  }
  async function showFrame(target,sync=true) {
    const token=++sequence;
    frame=Math.max(data.start_frame,Math.min(data.end_frame,target));
    loading=true;controls();message("Loading source frame "+frame+"…");
    const query=new URLSearchParams({frame:String(frame),zoom:el("bounce-zoom").value==="full" ? "2" : el("bounce-zoom").value});
    if (event) query.set("event_id",event.id);
    if (el("bounce-zoom").value==="full" || !event) query.set("full","true");
    try {
      const r=await response("/bounce-frame?"+query);
      const cropBounds=JSON.parse(r.headers.get("X-Crop-Bounds"));
      const nextUrl=URL.createObjectURL(await r.blob());
      if (token!==sequence) {URL.revokeObjectURL(nextUrl);return;}
      const previous=objectUrl;
      image.src=nextUrl;objectUrl=nextUrl;
      await image.decode();
      if (previous) URL.revokeObjectURL(previous);
      if (token!==sequence) return;
      bounds=cropBounds;image.hidden=false;el("bounce-image-empty").hidden=true;
      if (!point && event) point=[...event.point];
      paintPoint();
      const delta=event ? frame-event.frame : null;
      el("bounce-frame-label").textContent="Source frame "+frame+" · "+(frame/data.fps).toFixed(3)+" s"+
        (delta===0 ? " · bounce frame" : delta!==null ? " · "+(delta>0 ? "+" : "")+delta+(Math.abs(delta)===1 ? " frame" : " frames") : "");
      el("bounce-download").href=nextUrl;el("bounce-download").download="bounce_source_frame_"+frame+".jpg";el("bounce-download").hidden=false;
      if (sync) {video.pause();video.currentTime=(frame-data.start_frame+.5)/data.fps;}
      message("Exact source frame. The target marks a fixed ground location for comparison.");
    } catch (error) {if(token===sequence) message(error.message);}
    finally {if(token===sequence) {loading=false;controls();}}
  }
  function guarded(action) {if(!loading && !processing) action().catch(error=>{message(error.message);loading=false;controls();});}
  el("review-bounce-prev").onclick=()=>guarded(()=>showFrame(frame-1));
  el("review-bounce-next").onclick=()=>guarded(()=>showFrame(frame+1));
  el("bounce-home").onclick=()=>guarded(()=>showFrame(event.frame));
  el("bounce-zoom").onchange=()=>guarded(()=>showFrame(frame,false));
  el("bounce-event").onchange=()=>guarded(async()=>{
    menu(el("bounce-event").value);point=null;pointEdited=false;
    await showFrame(event.frame);await refreshDecision();
  });
  el("bounce-play-type").onchange=()=>guarded(refreshDecision);
  image.onclick=click=>{
    if(loading || processing || !bounds) return;
    const rect=image.getBoundingClientRect();
    point=[Math.max(0,Math.min(data.width-1,bounds[0]+(click.clientX-rect.left)/rect.width*(bounds[2]-bounds[0]))),
      Math.max(0,Math.min(data.height-1,bounds[1]+(click.clientY-rect.top)/rect.height*(bounds[3]-bounds[1])))];
    pointEdited=true;paintPoint();showDecision();controls();message("Contact point selected. Save this bounce frame to recalculate the call.");
  };
  const offsets={left:[-1,0],right:[1,0],up:[0,-1],down:[0,1]};
  document.querySelectorAll("[data-bounce-nudge]").forEach(button=>{
    button.onclick=()=>{
      if(!point || loading || processing || !bounds) return;
      const [dx,dy]=offsets[button.dataset.bounceNudge];
      point=[Math.max(0,Math.min(data.width-1,Math.round(point[0])+dx)),
             Math.max(0,Math.min(data.height-1,Math.round(point[1])+dy))];
      pointEdited=true;paintPoint();showDecision();controls();
    };
  });
  el("bounce-add").onclick=()=>guarded(async()=>{
    const target=data.start_frame+Math.floor(video.currentTime*data.fps);
    event=null;point=null;pointEdited=false;el("bounce-event").value="";el("bounce-zoom").value="full";el("bounce-play-type").value="unsure";
    el("bounce-kind").textContent="Manual review";
    await showFrame(target);
    message("Click the ground contact point, step through nearby frames, then save the bounce.");
  });
  el("bounce-confirm").onclick=()=>guarded(async()=>{
    loading=true;controls();
    try {
      const r=await response("/bounces",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({event_id:event?.id || null,frame,point,play_type:el("bounce-play-type").value})});
      data=await r.json();menu(data.saved_id);point=[...event.point];pointEdited=false;showDecision();
      el("bounce-zoom").value="2";
      await showFrame(event.frame);
      message("Contact and play type saved for this tracking result. This changes its review, not the detector weights. Use Update video marker to redraw the recording.");
    } finally {loading=false;controls();}
  });
  el("bounce-reject").onclick=()=>guarded(async()=>{
    if (!event) return;
    loading=true;controls();
    try {
      const rejecting=event.status!=="rejected";
      const r=await response("/bounces",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({event_id:event.id,frame:event.frame,point:event.point,
          play_type:event.play_type || "unsure",rejected:rejecting})});
      data=await r.json();pointEdited=false;menu(data.saved_id);point=[...event.point];showDecision();
      await showFrame(event.frame);
      message(rejecting ? "False bounce excluded from decisions. Select Update video marker to remove it from the saved playback." :
        "Bounce candidate restored. Review its source frames before using it for a delivery call.");
    } finally {loading=false;controls();}
  });
  el("bounce-update-video").onclick=()=>{if(!loading && !processing) el("redraw-trail").click();};
  window.addEventListener("ball-tracking-result",async ({detail})=>{
    processing=detail.processing;
    if(detail.job?.id===job?.id) {controls();return;}
    ++sequence;++decisionSequence;job=detail.job;data=null;event=null;bounds=null;point=null;pointEdited=false;loading=false;
    image.hidden=true;el("bounce-cross").hidden=true;el("bounce-download").hidden=true;
    el("bounce-image-empty").hidden=false;el("bounce-image-empty").textContent="Finding bounce candidates…";
    const visible=!!job && job.status==="finished";
    el("bounce-review").hidden=!visible;el("tracking-review-layout").classList.toggle("with-review",visible);
    controls();
    if(!visible) return;
    const id=job.id;
    try {
      const r=await response("/bounces");const found=await r.json();
      if(job?.id!==id) return;
      data=found;menu();showDecision();controls();
      if(event) {el("bounce-zoom").value="2";await showFrame(event.frame,false);}
      else {el("bounce-image-empty").textContent="Pause the video near a bounce and select Add bounce from video.";message(data.note);}
    } catch(error) {if(job?.id===id) message(error.message);}
  });
})();
