import re,sys
def sub(path, old, new, count=1):
    s=open(path).read(); assert old in s,(path,old[:60]); open(path,'w').write(s.replace(old,new,count))
# 1. adjustable camera
g='src/gamedefines.hpp'
s=open(g).read()
s=re.sub(r'const float _default_Camera(\w+) = ([\d.]+)f;', lambda m:f'#define _default_Camera{m[1]} GfEnvF("GF_CAM_{m[1].upper()}", {m[2]}f)', s)
i=s.index('#define _default_CameraZoom')
s=s[:i]+'''#include <cstdlib>
#include <string>
inline float GfEnvF(const char* name, float fallback) {
  const char* v = getenv(name);
  return v ? (float)atof(v) : fallback;
}
extern std::string g_touch_log;
extern std::string g_camera_log;
'''+s[i:]
open(g,'w').write(s)
# 2. touch log + per-player kits
t='src/onthepitch/team.cpp'
sub(t,'  match->SetLastTouchTeamID(GetID(), touchType);\n','''  match->SetLastTouchTeamID(GetID(), touchType);
  {
    int idx = -1;
    for (unsigned int i = 0; i < players.size(); i++) if (players[i] == player) idx = i;
    g_touch_log += std::to_string(match->GetActualTime_ms()) + "," +
        std::to_string(GetID()) + "," + std::to_string(idx) + "," +
        std::to_string((int)player->GetCurrentFunctionType()) + "," +
        std::to_string((int)touchType) + "\\n";
  }
''')
sub(t,'      kit = GetContext().surface_manager.Fetch(kitFilename);','''      if (getenv("GF_PLAYER_KITS")) {
        kitFilename = "media/objects/players/textures/kit_t" + int_to_str(GetID()) +
                      "_p" + int_to_str(i) + ".png";
      }
      kit = GetContext().surface_manager.Fetch(kitFilename);''')
sub(t,'void Team::SetLastTouchPlayer(','std::string g_touch_log;\nstd::string g_camera_log;\n\nvoid Team::SetLastTouchPlayer(')
# 3. camera pose, taken where it is handed to the renderer
m='src/onthepitch/match.cpp'
sub(m,'  camera->SetCapping(cameraNearCap, cameraFarCap);','''  camera->SetCapping(cameraNearCap, cameraFarCap);
  {
    Quaternion q = cameraNodeOrientation * cameraOrientation;
    g_camera_log = "";
    for (int i = 0; i < 4; i++) g_camera_log += std::to_string(q.elements[i]) + ",";
    for (int i = 0; i < 3; i++) g_camera_log += std::to_string(cameraNodePosition.coords[i]) + ",";
    g_camera_log += std::to_string(cameraFOV);
  }''')
# 4. python API
a='ai.cpp'
sub(a,'class GameEnv_Python : public GameEnv {\n public:','''class GameEnv_Python : public GameEnv {
 public:
  std::string pop_touches() { std::string s = g_touch_log; g_touch_log.clear(); return s; }
  std::string camera_pose() { return g_camera_log; }''')
sub(a,'      .def("start_game", &GameEnv_Python::start_game)','''      .def("pop_touches", &GameEnv_Python::pop_touches)
      .def("camera_pose", &GameEnv_Python::camera_pose)
      .def("start_game", &GameEnv_Python::start_game)''')
# 5. no overlays: the radar and the name tags would give the answers away
for old, new in (('  radar->Show();', '  if (getenv("GF_NO_HUD")) radar->Hide(); else radar->Show();'),
                 ('  scoreboard->Show();', '  if (getenv("GF_NO_HUD")) scoreboard->Hide(); else scoreboard->Show();'),
                 ('  messageCaption->Show();', '  if (!getenv("GF_NO_HUD")) messageCaption->Show();')):
    sub(m, old, new)
p='src/onthepitch/player/player.cpp'
sub(p, '  nameCaption->Show();\n', '  if (!getenv("GF_NO_HUD")) nameCaption->Show();\n')
sub(p, '  buf_nameCaptionShowCondition = ExternalControllerActive();', '  buf_nameCaptionShowCondition = false;\n  if (getenv("GF_NO_HUD")) return;\n  buf_nameCaptionShowCondition = ExternalControllerActive();')
# 6. cheaper texture filtering for a CPU-only machine
sub('src/systems/graphics/rendering/opengl_renderer3d.cpp', '''                      &largest_supported_anisotropy);
''', '''                      &largest_supported_anisotropy);
  if (getenv("GF_NO_HUD")) largest_supported_anisotropy = 1;
''')
# 7. a depth clear needs depth writes on; only the overlay code used to restore that
sub('src/systems/graphics/rendering/opengl_renderer3d.cpp', '  if (clearDepth) mask |= GL_DEPTH_BUFFER_BIT;',
    '  if (clearDepth) {\n    SetDepthMask(true);\n    mask |= GL_DEPTH_BUFFER_BIT;\n  }')
# 8. optional: more of the actions the simulated teams rarely produce (GF_RESTARTS and GF_CLEARANCES are chances)
r='src/onthepitch/referee.cpp'
sub(r,'          buffer.restartPos = Vector3(pitchHalfW * 0.92 * -lastSide, 0, 0);\n          buffer.teamID = 1 - lastTouchTeam->GetID();',
'''          buffer.restartPos = Vector3(pitchHalfW * 0.92 * -lastSide, 0, 0);
          buffer.teamID = 1 - lastTouchTeam->GetID();
          if (boostrandom(0.0f, 1.0f) < GfEnvF("GF_RESTARTS", 0.0f)) {
            buffer.desiredSetPiece = e_GameMode_Corner;
            buffer.restartPos = Vector3(pitchHalfW * -lastSide, ballPos.coords[1] > 0 ? pitchHalfH : -pitchHalfH, 0);
            buffer.teamID = lastTouchTeam->GetID();
          }''')
sub(r,'      buffer.restartPos = foul.foulPosition;','''      buffer.restartPos = foul.foulPosition;
      if (boostrandom(0.0f, 1.0f) < GfEnvF("GF_RESTARTS", 0.0f)) {
        buffer.desiredSetPiece = e_GameMode_ThrowIn;
        buffer.restartPos.coords[0] = clamp(foul.foulPosition.coords[0], -pitchHalfW + 0.6f, pitchHalfW - 0.6f);
        buffer.restartPos.coords[1] = foul.foulPosition.coords[1] > 0 ? pitchHalfH : -pitchHalfH;
        buffer.restartPos.coords[2] = 0;
      }''')
sub('src/onthepitch/player/controller/elizacontroller.cpp','  // panic\n  float mindSet','''  if (CastPlayer()->GetDynamicFormationEntry().role != e_PlayerRole_GK &&
      fabs(CastPlayer()->GetPosition().coords[0] - pitchHalfW * team->GetDynamicSide()) < 34.0f &&
      boostrandom(0.0f, 1.0f) < GfEnvF("GF_CLEARANCES", 0.0f)) {
    Player *near = AI_GetClosestPlayer(match->GetTeam(1 - team->GetID()), CastPlayer()->GetPosition(), false, 0);
    if (near && (near->GetPosition() - CastPlayer()->GetPosition()).GetLength() < 3.8f) _AddPanicPass(commandQueue);
  }

  // panic
  float mindSet''')
