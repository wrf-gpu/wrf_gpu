! Native WRF ESMF clock replay from the FDDA H180 critic receipt.
! Replicates set_timekeeping, the initial ring, and pre-solve clear.
program fdda_alarm
  use ESMF_Mod
  implicit none
  type(ESMF_Time) :: initial, now_time
  type(ESMF_TimeInterval) :: dt, interval, fdda_span, run_span
  type(ESMF_Clock) :: clock
  type(ESMF_Alarm) :: alarm
  integer :: i, rc, seconds, cadence, yy, mm, dd, step
  character(len=128) :: timestr, arg

  call get_command_argument(1,arg)
  read(arg,*) yy
  call get_command_argument(2,arg)
  read(arg,*) mm
  call get_command_argument(3,arg)
  read(arg,*) dd
  call get_command_argument(4,arg)
  read(arg,*) cadence
  call get_command_argument(5,arg)
  read(arg,*) step
  call ESMF_Initialize(defaultcalkind=ESMF_CAL_GREGORIAN, rc=rc)
  call check(rc)
  call ESMF_TimeSet(initial, yy=yy, mm=mm, dd=dd, h=0, m=0, s=0, rc=rc)
  call check(rc)
  call ESMF_TimeIntervalSet(dt, s=step, rc=rc)
  call check(rc)
  call ESMF_TimeIntervalSet(interval, m=cadence, rc=rc)
  call check(rc)
  call ESMF_TimeIntervalSet(fdda_span, h=6, rc=rc)
  call check(rc)
  call ESMF_TimeIntervalSet(run_span, h=12, rc=rc)
  call check(rc)
  clock = ESMF_ClockCreate(name='native domain', TimeStep=dt, StartTime=initial, StopTime=initial+run_span, rc=rc)
  call check(rc)
  alarm = ESMF_AlarmCreate(clock=clock, RingTime=initial, RingInterval=interval, StopTime=initial+fdda_span, rc=rc)
  call check(rc)
  call ESMF_AlarmRingerOff(alarm, rc=rc)
  call check(rc)
  call ESMF_AlarmRingerOn(alarm, rc=rc)
  call check(rc)
  do i=0,43200/step-1
     if (ESMF_AlarmIsRinging(alarm, rc=rc)) then
       call check(rc)
       call ESMF_ClockGet(clock, CurrTime=now_time, rc=rc)
       call check(rc)
       call ESMF_TimeGet(now_time, timeString=timestr, rc=rc)
       call check(rc)
       seconds=i*step
       write(*,'(I0,1X,I0,1X,A)') i,seconds,trim(timestr)
       call ESMF_AlarmRingerOff(alarm, rc=rc)
       call check(rc)
     endif
     call ESMF_ClockAdvance(clock, rc=rc)
     call check(rc)
  enddo
contains
  subroutine check(rc)
    integer :: rc
    if (rc/=ESMF_SUCCESS) stop 17
  end subroutine
end program

subroutine wrf_error_fatal(msg)
  character(len=*) :: msg
  print *, msg
  stop 18
end subroutine
