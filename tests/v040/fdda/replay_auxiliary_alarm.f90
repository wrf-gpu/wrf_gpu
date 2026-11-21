! Replay WRF's set_timekeeping/domain_alarm_create and the restart timer
! restore in input_wrf. Clock and alarm operations come from libesmf_time.a.
program replay_auxiliary_alarm
  use esmf_mod
  implicit none
  type(ESMF_Time) :: start_time, now, stop_time, alarm_stop, first_ring, previous_ring
  type(ESMF_TimeInterval) :: timestep, interval, elapsed, remaining
  type(ESMF_Clock) :: clock
  type(ESMF_Alarm) :: alarm
  integer :: dt_num, dt_den, cadence, cutoff, run_length, from_step, step, seconds, until_ring, status
  logical :: saved_ringing

  read (*,*) dt_num, dt_den, cadence, cutoff, run_length, from_step
  call ESMF_Initialize(defaultcalkind=ESMF_CAL_GREGORIAN, rc=status)
  if (status /= ESMF_SUCCESS) stop 1
  call ESMF_TimeSet(start_time, YY=2026, MM=5, DD=17, rc=status)
  if (status /= ESMF_SUCCESS) stop 2
  call ESMF_TimeIntervalSet(timestep, S=dt_num/dt_den, Sn=mod(dt_num,dt_den), Sd=dt_den)
  call ESMF_TimeIntervalSet(interval, S=cadence)
  call ESMF_TimeIntervalSet(elapsed, S=cutoff)
  alarm_stop = start_time + elapsed
  call ESMF_TimeIntervalSet(elapsed, S=run_length)
  stop_time = start_time + elapsed
  clock = ESMF_ClockCreate(TimeStep=timestep, StartTime=start_time, StopTime=stop_time)
  alarm = ESMF_AlarmCreate(clock=clock, RingTime=start_time, RingInterval=interval, StopTime=alarm_stop)
  call ESMF_AlarmRingerOn(alarm)

  ! Save at a pre-solve boundary, as output_wrf does. A restarted domain
  ! clock begins there. Its auxinput alarm phase is restored from metadata.
  if (from_step > 0) then
    do step = 0, from_step - 1
      call ESMF_AlarmRingerOff(alarm)
      call ESMF_ClockAdvance(clock)
    end do
    saved_ringing = ESMF_AlarmIsRinging(alarm)
    call ESMF_ClockGet(clock, CurrTime=now)
    call ESMF_AlarmGet(alarm, PrevRingTime=previous_ring, RingInterval=interval)
    elapsed = now - previous_ring
    call ESMF_TimeIntervalGet(elapsed, S=seconds)
    until_ring = cadence - seconds
    call ESMF_TimeIntervalSet(remaining, S=until_ring)
    first_ring = now + remaining
    clock = ESMF_ClockCreate(TimeStep=timestep, StartTime=now, StopTime=stop_time)
    call ESMF_TimeIntervalSet(elapsed, S=cutoff)
    alarm = ESMF_AlarmCreate(clock=clock, RingTime=now, RingInterval=interval, StopTime=now+elapsed)
    call ESMF_AlarmSet(alarm, RingInterval=interval, RingTime=first_ring)
    if (saved_ringing) call ESMF_AlarmRingerOn(alarm)
  end if

  step = from_step
  do while (step * dt_num < run_length * dt_den)
    if (ESMF_AlarmIsRinging(alarm)) then
      call ESMF_ClockGet(clock, CurrTime=now)
      elapsed = now - start_time
      call ESMF_TimeIntervalGet(elapsed, S=seconds)
      write (*,'(I0,1X,I0)') step, seconds
      call ESMF_AlarmRingerOff(alarm)
    end if
    call ESMF_ClockAdvance(clock)
    step = step + 1
  end do
end program

subroutine wrf_error_fatal(message)
  implicit none
  character(*), intent(in) :: message
  print *, message
  stop 3
end subroutine
